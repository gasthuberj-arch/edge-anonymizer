use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use clap::ValueEnum;
use gstreamer as gst;
use gstreamer::glib;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_rtsp_server as gst_rtsp_server;
use gstreamer_rtsp_server::prelude::*;
use gstreamer_video as gst_video;

use crate::anonymize::AnonymizedFrame;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EncoderKind {
    Auto,
    X264,
    Nvenc,
}

#[derive(Debug, Clone)]
pub struct RtspConfig {
    pub enabled: bool,
    pub bind_addr: String,
    pub port: u16,
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub encoder: EncoderKind,
}

pub struct RtspPublisher {
    active_appsrc: Arc<Mutex<Option<gst_app::AppSrc>>>,
    stride_bytes: usize,
    width: u32,
    height: u32,
    use_rgba: bool,
    main_loop: Option<glib::MainLoop>,
    thread: Option<JoinHandle<()>>,
}

fn select_launch_pipeline(encoder: EncoderKind) -> Result<(bool, &'static str)> {
    let resolved = match encoder {
        EncoderKind::Auto => {
            if gst::ElementFactory::find("nvv4l2h264enc").is_some() {
                EncoderKind::Nvenc
            } else {
                EncoderKind::X264
            }
        }
        other => other,
    };

    match resolved {
        EncoderKind::X264 | EncoderKind::Auto => Ok((
            false,
            "( appsrc name=src is-live=true format=time do-timestamp=true block=false \
               max-buffers=1 leaky-type=downstream ! \
               videoconvert n-threads=4 ! video/x-raw,format=I420 ! \
               x264enc tune=zerolatency speed-preset=ultrafast threads=4 ! \
               video/x-h264,profile=baseline ! \
               rtph264pay name=pay0 pt=96 config-interval=1 )",
        )),
        EncoderKind::Nvenc => {
            if gst::ElementFactory::find("nvv4l2h264enc").is_none() {
                anyhow::bail!("Requested nvenc encoder, but GStreamer element `nvv4l2h264enc` is unavailable");
            }
            Ok((
                true,
                "( appsrc name=src is-live=true format=time do-timestamp=true block=false \
                   max-buffers=1 leaky-type=downstream ! \
                   nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! \
                   nvv4l2h264enc maxperf-enable=true preset-level=1 profile=0 control-rate=1 \
                   insert-sps-pps=true insert-vui=true iframeinterval=30 idrinterval=30 ! \
                   h264parse ! rtph264pay name=pay0 pt=96 config-interval=1 )",
            ))
        }
    }
}

impl RtspPublisher {
    pub fn start(cfg: &RtspConfig) -> Result<Self> {
        let active_appsrc: Arc<Mutex<Option<gst_app::AppSrc>>> = Arc::new(Mutex::new(None));

        if !cfg.enabled {
            tracing::info!("RTSP server disabled (--no-rtsp)");
            return Ok(Self {
                active_appsrc,
                stride_bytes: (cfg.width * 3) as usize,
                width: cfg.width,
                height: cfg.height,
                use_rgba: false,
                main_loop: None,
                thread: None,
            });
        }

        let (use_rgba, launch_str) = select_launch_pipeline(cfg.encoder)?;
        let video_fmt = if use_rgba {
            gst_video::VideoFormat::Rgba
        } else {
            gst_video::VideoFormat::Rgb
        };
        let video_info = gst_video::VideoInfo::builder(video_fmt, cfg.width, cfg.height)
            .fps(gst::Fraction::new(cfg.fps as i32, 1))
            .build()
            .context("Failed to construct RTSP VideoInfo")?;

        let caps = video_info
            .to_caps()
            .context("Failed to build RTSP caps")?;
        let stride_bytes = video_info.stride()[0].max(0) as usize;
        let main_ctx = glib::MainContext::new();
        let main_loop = glib::MainLoop::new(Some(&main_ctx), false);

        let server = gst_rtsp_server::RTSPServer::new();
        server.set_address(&cfg.bind_addr);
        server.set_service(&cfg.port.to_string());

        let mounts = server
            .mount_points()
            .context("RTSPServer has no mount points")?;
        let factory = gst_rtsp_server::RTSPMediaFactory::new();
        factory.set_shared(true);
        factory.set_launch(launch_str);

        let slot_for_factory = Arc::clone(&active_appsrc);
        let caps_for_factory = caps.clone();
        factory.connect_media_configure(move |_factory, media| {
            let elem = media.element();
            let Ok(bin) = elem.dynamic_cast::<gst::Bin>() else {
                tracing::error!("RTSP media element is not a GstBin");
                return;
            };
            let Some(src_elem) = bin.by_name("src") else {
                tracing::error!("RTSP media pipeline missing appsrc 'src'");
                return;
            };
            let Ok(appsrc) = src_elem.dynamic_cast::<gst_app::AppSrc>() else {
                tracing::error!("RTSP element 'src' is not an AppSrc");
                return;
            };

            appsrc.set_caps(Some(&caps_for_factory));
            appsrc.set_format(gst::Format::Time);

            if let Ok(mut guard) = slot_for_factory.lock() {
                *guard = Some(appsrc);
            }

            let slot_on_unprepare = Arc::clone(&slot_for_factory);
            media.connect_unprepared(move |_| {
                if let Ok(mut guard) = slot_on_unprepare.lock() {
                    *guard = None;
                }
                tracing::info!("RTSP stream unprepared (0 active clients); encoder idle");
            });

            tracing::info!("RTSP client attached; on-demand H.264 encoder active");
        });

        let mount_path = if cfg.path.starts_with('/') {
            cfg.path.clone()
        } else {
            format!("/{}", cfg.path)
        };
        mounts.add_factory(&mount_path, factory);

        let _attach_id = server
            .attach(Some(&main_ctx))
            .context("Failed to attach RTSPServer to GLib MainContext")?;

        let loop_for_thread = main_loop.clone();
        let thread = thread::Builder::new()
            .name("rtsp-mainloop".to_string())
            .spawn(move || {
                // Keep `server` alive inside this thread for the duration of the loop.
                let _keep_server = server;
                loop_for_thread.run();
            })?;

        tracing::info!(
            url = format!("rtsp://{}:{}{}", cfg.bind_addr, cfg.port, mount_path),
            launch = %launch_str,
            "On-demand RTSP server listening"
        );

        Ok(Self {
            active_appsrc,
            stride_bytes,
            width: cfg.width,
            height: cfg.height,
            use_rgba,
            main_loop: Some(main_loop),
            thread: Some(thread),
        })
    }

    pub fn push_frame(&self, frame: &AnonymizedFrame) {
        let maybe_src = self
            .active_appsrc
            .lock()
            .ok()
            .and_then(|guard| guard.clone());
        let Some(appsrc) = maybe_src else {
            return;
        };

        let row_bytes = (self.width * 3) as usize;
        let h = self.height as usize;
        let total_bytes = self.stride_bytes * h;

        let Ok(mut buffer) = gst::Buffer::with_size(total_bytes) else {
            return;
        };
        {
            let Some(buf_ref) = buffer.get_mut() else {
                return;
            };
            let Ok(mut map) = buf_ref.map_writable() else {
                return;
            };
            let dst = map.as_mut_slice();
            if self.use_rgba {
                crate::postproc_simd::rgb_to_rgba_simd(
                    &frame.data,
                    self.width,
                    self.height,
                    dst,
                    self.stride_bytes,
                );
            } else if self.stride_bytes == row_bytes && frame.data.len() >= total_bytes {
                dst[..total_bytes].copy_from_slice(&frame.data[..total_bytes]);
            } else {
                for y in 0..h {
                    let s_off = y * row_bytes;
                    let d_off = y * self.stride_bytes;
                    if s_off + row_bytes <= frame.data.len() && d_off + row_bytes <= dst.len() {
                        dst[d_off..d_off + row_bytes]
                            .copy_from_slice(&frame.data[s_off..s_off + row_bytes]);
                    }
                }
            }
        }

        let _ = appsrc.push_buffer(buffer);
    }
}

impl Drop for RtspPublisher {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.active_appsrc.lock() {
            *guard = None;
        }
        if let Some(main_loop) = &self.main_loop {
            main_loop.quit();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}
