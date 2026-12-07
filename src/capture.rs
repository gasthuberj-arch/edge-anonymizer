use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use clap::ValueEnum;
use crossbeam_channel::{Receiver, TrySendError};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use zeroize::Zeroize;

use crate::anonymize::RawFrame;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SourceKind {
    Synthetic,
    Usb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DecoderKind {
    Auto,
    Nvdec,
    Cpu,
}

#[derive(Debug, Clone)]
pub struct CaptureConfig {
    pub source: SourceKind,
    pub decoder: DecoderKind,
    pub device: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

pub struct CaptureHandle {
    pipeline: gst::Pipeline,
}

impl CaptureHandle {
    pub fn stop(&self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }

    /// Drain pending GStreamer bus messages and return an error description if
    /// the capture pipeline reported an unrecoverable `Error` or `Eos` (for
    /// example after a USB camera disconnect / `uvcvideo` URB failure).
    pub fn poll_bus_failure(&self) -> Option<String> {
        let bus = self.pipeline.bus()?;
        while let Some(msg) = bus.pop() {
            match msg.view() {
                gst::MessageView::Error(err) => {
                    let src = err
                        .src()
                        .map(|s| s.path_string().to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    let debug = err.debug().map(|d| d.to_string()).unwrap_or_default();
                    return Some(format!(
                        "GStreamer capture error from {src}: {} (debug: {debug})",
                        err.error()
                    ));
                }
                gst::MessageView::Eos(_) => {
                    return Some(
                        "GStreamer capture pipeline reached EOS unexpectedly".to_string(),
                    );
                }
                _ => {}
            }
        }
        None
    }
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn wipe_buffer_inplace(buf: &mut gst::Buffer) -> bool {
    if let Some(bref) = buf.get_mut() {
        if let Ok(mut wmap) = bref.map_writable() {
            wmap.as_mut_slice().zeroize();
            return true;
        }
    }
    false
}

fn wipe_sample_buffer(sample: gst::Sample) -> bool {
    let maybe_buf = sample.buffer_owned();
    drop(sample);
    if let Some(mut buf) = maybe_buf {
        wipe_buffer_inplace(&mut buf)
    } else {
        false
    }
}

fn copy_rgb_tight(src: &[u8], width: u32, height: u32, stride: usize) -> Vec<u8> {
    let row_bytes = (width * 3) as usize;
    let h = height as usize;
    if stride == row_bytes && src.len() >= row_bytes * h {
        return src[..row_bytes * h].to_vec();
    }

    let mut out = vec![0u8; row_bytes * h];
    for y in 0..h {
        let s_off = y * stride;
        let d_off = y * row_bytes;
        if s_off + row_bytes <= src.len() {
            out[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
        }
    }
    out
}

pub fn start_capture(cfg: &CaptureConfig) -> Result<(CaptureHandle, Receiver<RawFrame>)> {
    let pipeline_desc = match cfg.source {
        SourceKind::Synthetic => format!(
            "videotestsrc is-live=true pattern=smpte ! \
             video/x-raw,format=RGB,width={w},height={h},framerate={fps}/1 ! \
             appsink name=sink",
            w = cfg.width,
            h = cfg.height,
            fps = cfg.fps,
        ),
        SourceKind::Usb => {
            let has_nvdec = gst::ElementFactory::find("nvv4l2decoder").is_some()
                && gst::ElementFactory::find("nvvidconv").is_some();
            let use_nvdec = match cfg.decoder {
                DecoderKind::Auto => has_nvdec,
                DecoderKind::Nvdec => {
                    if !has_nvdec {
                        anyhow::bail!(
                            "Requested nvdec MJPEG decoder, but GStreamer elements `nvv4l2decoder`/`nvvidconv` are unavailable"
                        );
                    }
                    true
                }
                DecoderKind::Cpu => false,
            };

            if use_nvdec {
                format!(
                    "v4l2src device={dev} ! \
                     image/jpeg,width={w},height={h},framerate={fps}/1 ! \
                     nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=RGBA ! \
                     appsink name=sink",
                    dev = cfg.device,
                    w = cfg.width,
                    h = cfg.height,
                    fps = cfg.fps,
                )
            } else {
                format!(
                    "v4l2src device={dev} ! \
                     image/jpeg,width={w},height={h},framerate={fps}/1 ! \
                     jpegdec ! videoconvert ! video/x-raw,format=RGB ! \
                     appsink name=sink",
                    dev = cfg.device,
                    w = cfg.width,
                    h = cfg.height,
                    fps = cfg.fps,
                )
            }
        }
    };

    tracing::info!(pipeline = %pipeline_desc, "Starting GStreamer capture pipeline");

    let element = gst::parse::launch(&pipeline_desc)
        .with_context(|| format!("Failed to parse capture pipeline: {pipeline_desc}"))?;
    let pipeline = element
        .dynamic_cast::<gst::Pipeline>()
        .map_err(|_| anyhow::anyhow!("Capture element is not a GstPipeline"))?;

    let sink_elem = pipeline
        .by_name("sink")
        .context("Capture pipeline missing appsink 'sink'")?;
    let appsink = sink_elem
        .dynamic_cast::<gst_app::AppSink>()
        .map_err(|_| anyhow::anyhow!("Element 'sink' is not an AppSink"))?;

    appsink.set_max_buffers(1);
    appsink.set_drop(true);
    appsink.set_sync(matches!(cfg.source, SourceKind::Synthetic));

    // Bounded capacity 1: drops stale/newest raw frames rather than queueing raw images in RAM.
    let (tx, rx) = crossbeam_channel::bounded::<RawFrame>(1);
    let frame_counter = AtomicU64::new(0);
    let fallback_w = cfg.width;
    let fallback_h = cfg.height;

    appsink.set_callbacks(
        gst_app::AppSinkCallbacks::builder()
            .new_sample(move |sink| {
                let sample = sink.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                let frame_id = frame_counter.fetch_add(1, Ordering::Relaxed) + 1;

                let (fmt, w, h, stride) = sample
                    .caps()
                    .and_then(|c| gst_video::VideoInfo::from_caps(c).ok())
                    .map(|info| {
                        (
                            info.format(),
                            info.width(),
                            info.height(),
                            info.stride()[0].max(0) as usize,
                        )
                    })
                    .unwrap_or((
                        gst_video::VideoFormat::Rgb,
                        fallback_w,
                        fallback_h,
                        (fallback_w * 3) as usize,
                    ));

                let raw_frame = {
                    let buffer = sample.buffer().ok_or(gst::FlowError::Error)?;
                    let pts_ns = buffer.pts().map(|t| t.nseconds()).unwrap_or(0);
                    let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
                    let bytes = if fmt == gst_video::VideoFormat::Rgba {
                        crate::postproc_simd::rgba_to_rgb_simd(map.as_slice(), w, h, stride)
                    } else {
                        copy_rgb_tight(map.as_slice(), w, h, stride)
                    };
                    RawFrame::new(w, h, frame_id, pts_ns, bytes)
                };

                // Wipe GstBuffer in-place before dropping sample when exclusively owned.
                let _ = wipe_sample_buffer(sample);

                match tx.try_send(raw_frame) {
                    Ok(()) => Ok(gst::FlowSuccess::Ok),
                    Err(TrySendError::Full(dropped)) => {
                        drop(dropped);
                        Ok(gst::FlowSuccess::Ok)
                    }
                    Err(TrySendError::Disconnected(dropped)) => {
                        drop(dropped);
                        Err(gst::FlowError::Eos)
                    }
                }
            })
            .build(),
    );

    pipeline
        .set_state(gst::State::Playing)
        .context("Failed to start GStreamer capture pipeline")?;

    Ok((CaptureHandle { pipeline }, rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wipe_buffer_inplace_zeroes_exclusively_owned_buffer() {
        let _ = gst::init();
        let mut buf = gst::Buffer::with_size(64).expect("allocate gst buffer");
        {
            let bref = buf.get_mut().expect("mutable buffer");
            let mut wmap = bref.map_writable().expect("writable map");
            wmap.as_mut_slice().fill(0xAB);
        }

        assert!(wipe_buffer_inplace(&mut buf));
        let rmap = buf.map_readable().expect("readable map");
        assert!(rmap.as_slice().iter().all(|&b| b == 0x00));
    }

    #[test]
    fn wipe_sample_buffer_drops_sample_before_wiping() {
        let _ = gst::init();
        let sample = {
            let mut buf = gst::Buffer::with_size(64).expect("allocate gst buffer");
            {
                let bref = buf.get_mut().expect("mutable buffer");
                let mut wmap = bref.map_writable().expect("writable map");
                wmap.as_mut_slice().fill(0xCD);
            }
            gst::Sample::builder().buffer(&buf).build()
        };

        assert!(wipe_sample_buffer(sample));
    }

    #[test]
    fn poll_bus_failure_detects_error_message() {
        let _ = gst::init();
        let pipeline = gst::Pipeline::new();
        let bus = pipeline.bus().expect("pipeline has a bus");
        bus.set_flushing(false);
        let msg = gst::message::Error::new(gst::CoreError::Failed, "usb disconnect");
        assert!(bus.post(msg).is_ok());

        let handle = CaptureHandle { pipeline };
        let failure = handle
            .poll_bus_failure()
            .expect("expected bus error message");
        assert!(failure.contains("usb disconnect"), "unexpected: {failure}");
        assert!(handle.poll_bus_failure().is_none());
    }

    #[test]
    fn poll_bus_failure_detects_eos_message() {
        let _ = gst::init();
        let pipeline = gst::Pipeline::new();
        let bus = pipeline.bus().expect("pipeline has a bus");
        bus.set_flushing(false);
        let msg = gst::message::Eos::new();
        assert!(bus.post(msg).is_ok());

        let handle = CaptureHandle { pipeline };
        let failure = handle
            .poll_bus_failure()
            .expect("expected bus EOS message");
        assert!(failure.contains("EOS"), "unexpected: {failure}");
        assert!(handle.poll_bus_failure().is_none());
    }
}
