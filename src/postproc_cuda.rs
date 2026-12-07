use std::ffi::{CStr, c_char, c_int};
use std::ptr::NonNull;

use anyhow::Result;
use zeroize::Zeroizing;

use crate::anonymize::{
    AnonymizeConfig, FrameDetections, InputTensor, MODEL_SIZE, MaskMode, NUM_MASK_PROTOS,
    PROTO_SIZE, Postprocessor, RawFrame, letterbox_geometry,
};

mod ffi {
    use super::{c_char, c_int};

    #[repr(C)]
    pub struct CudaPostproc {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CudaSegCand {
        pub x1: f32,
        pub y1: f32,
        pub x2: f32,
        pub y2: f32,
        pub coeffs: [f32; 32],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CudaPoseBox {
        pub x1: f32,
        pub y1: f32,
        pub x2: f32,
        pub y2: f32,
    }

    extern "C" {
        pub fn cuda_postproc_create(
            max_w: u32,
            max_h: u32,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut CudaPostproc;

        pub fn cuda_postproc_letterbox(
            ctx: *mut CudaPostproc,
            src_rgb: *const u8,
            src_w: u32,
            src_h: u32,
            new_w: u32,
            new_h: u32,
            pad_x: u32,
            pad_y: u32,
            scale: f32,
            tensor_out: *mut f32,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn cuda_postproc_anonymize(
            ctx: *mut CudaPostproc,
            rgb_inout: *mut u8,
            src_w: u32,
            src_h: u32,
            pad_x: u32,
            pad_y: u32,
            scale: f32,
            mask_threshold: f32,
            dilation_px: u32,
            seg_protos: *const f32,
            cands: *const CudaSegCand,
            num_cands: u32,
            poses: *const CudaPoseBox,
            num_poses: u32,
            out_masked_pixels: *mut u32,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn cuda_postproc_destroy(ctx: *mut CudaPostproc);
    }
}

pub struct CudaPostprocessor {
    ctx: NonNull<ffi::CudaPostproc>,
    cand_buf: Vec<ffi::CudaSegCand>,
    pose_buf: Vec<ffi::CudaPoseBox>,
    cpu_fallback: crate::postproc_simd::CpuSimdPostprocessor,
}

// SAFETY: CudaPostproc owns its own cudaStream_t and device buffers; access is exclusive via &mut self.
unsafe impl Send for CudaPostprocessor {}

impl CudaPostprocessor {
    fn err_string(buf: &[c_char]) -> String {
        // SAFETY: error buffer is zero-initialized and null-terminated by snprintf on error.
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
        cstr.to_string_lossy().into_owned()
    }

    pub fn new(max_width: u32, max_height: u32) -> Result<Self> {
        let mut err_buf = vec![0 as c_char; 512];
        // SAFETY: valid mutable error buffer of known size.
        let ptr = unsafe { ffi::cuda_postproc_create(max_width, max_height, err_buf.as_mut_ptr(), err_buf.len()) };
        let ctx = NonNull::new(ptr).ok_or_else(|| {
            anyhow::anyhow!("Failed to initialize CUDA postprocessor: {}", Self::err_string(&err_buf))
        })?;
        Ok(Self {
            ctx,
            cand_buf: Vec::with_capacity(16),
            pose_buf: Vec::with_capacity(16),
            cpu_fallback: crate::postproc_simd::CpuSimdPostprocessor::new(),
        })
    }
}

impl Drop for CudaPostprocessor {
    fn drop(&mut self) {
        // SAFETY: `ctx` was created by `cuda_postproc_create` and is destroyed once on drop.
        unsafe {
            ffi::cuda_postproc_destroy(self.ctx.as_ptr());
        }
    }
}

impl Postprocessor for CudaPostprocessor {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn letterbox_preprocess(&mut self, frame: &RawFrame) -> InputTensor {
        let (scale, new_w, new_h, pad_x, pad_y) = letterbox_geometry(frame.width, frame.height);
        let plane_len = (MODEL_SIZE * MODEL_SIZE) as usize;
        let mut tensor = vec![0.0_f32; 3 * plane_len];

        let expected = (frame.width as usize)
            .saturating_mul(frame.height as usize)
            .saturating_mul(3);
        let src = frame.data.as_slice();
        let valid = src.len() >= expected && frame.width > 0 && frame.height > 0;
        let mut err_buf = [0 as c_char; 512];

        // SAFETY: pointers stay valid for the synchronous kernel call; fallback to host CPU fill if input short.
        let rc = if valid {
            unsafe {
                ffi::cuda_postproc_letterbox(
                    self.ctx.as_ptr(),
                    src.as_ptr(),
                    frame.width,
                    frame.height,
                    new_w,
                    new_h,
                    pad_x,
                    pad_y,
                    scale,
                    tensor.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            }
        } else {
            tensor.fill(114.0_f32 / 255.0_f32);
            0
        };

        if rc != 0 {
            tracing::warn!(
                err = %Self::err_string(&err_buf),
                "CUDA letterbox kernel failed; falling back to CPU scalar letterbox"
            );
            return crate::anonymize::letterbox_preprocess(frame);
        }

        InputTensor {
            model_width: MODEL_SIZE,
            model_height: MODEL_SIZE,
            src_width: frame.width,
            src_height: frame.height,
            scale,
            pad_x,
            pad_y,
            data: Zeroizing::new(tensor),
        }
    }

    fn anonymize_inplace(
        &mut self,
        frame: &mut RawFrame,
        detections: &FrameDetections<'_>,
        tensor: &InputTensor,
        cfg: &AnonymizeConfig,
    ) -> Result<usize> {
        if detections.seg_candidates.is_empty() && detections.pose_detections.is_empty() {
            return Ok(0);
        }

        if cfg.mask_mode != MaskMode::All {
            return self
                .cpu_fallback
                .anonymize_inplace(frame, detections, tensor, cfg);
        }

        let pixels = (frame.width as usize).saturating_mul(frame.height as usize);
        let rgb = frame.data.as_mut_slice();
        if pixels == 0 || rgb.len() < pixels * 3 {
            return Ok(0);
        }

        let expected_protos = NUM_MASK_PROTOS * PROTO_SIZE * PROTO_SIZE;
        let has_valid_protos = detections.seg_protos.len() >= expected_protos;

        self.cand_buf.clear();
        if has_valid_protos {
            self.cand_buf
                .extend(detections.seg_candidates.iter().map(|c| ffi::CudaSegCand {
                    x1: c.bbox.x1,
                    y1: c.bbox.y1,
                    x2: c.bbox.x2,
                    y2: c.bbox.y2,
                    coeffs: c.coeffs,
                }));
        }

        self.pose_buf.clear();
        self.pose_buf
            .extend(detections.pose_detections.iter().map(|p| ffi::CudaPoseBox {
                x1: p.bbox.x1,
                y1: p.bbox.y1,
                x2: p.bbox.x2,
                y2: p.bbox.y2,
            }));

        let cands_ptr = if self.cand_buf.is_empty() {
            std::ptr::null()
        } else {
            self.cand_buf.as_ptr()
        };
        let protos_ptr = if self.cand_buf.is_empty() {
            std::ptr::null()
        } else {
            detections.seg_protos.as_ptr()
        };
        let poses_ptr = if self.pose_buf.is_empty() {
            std::ptr::null()
        } else {
            self.pose_buf.as_ptr()
        };

        let mut masked_pixels: u32 = 0;
        let mut err_buf = [0 as c_char; 512];
        // SAFETY: all input/output buffers are length-checked above and outlive the synchronous C call.
        let rc = unsafe {
            ffi::cuda_postproc_anonymize(
                self.ctx.as_ptr(),
                rgb.as_mut_ptr(),
                frame.width,
                frame.height,
                tensor.pad_x,
                tensor.pad_y,
                tensor.scale,
                cfg.mask_threshold,
                cfg.mask_dilation_px,
                protos_ptr,
                cands_ptr,
                self.cand_buf.len() as u32,
                poses_ptr,
                self.pose_buf.len() as u32,
                &mut masked_pixels,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if rc != 0 {
            anyhow::bail!("CUDA anonymization failed: {}", Self::err_string(&err_buf));
        }

        Ok(masked_pixels as usize)
    }
}
