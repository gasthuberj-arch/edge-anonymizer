use anyhow::Result;
use zeroize::Zeroizing;

use crate::anonymize::{
    ANON_RGB, AnonymizeConfig, FrameDetections, InputTensor, MODEL_SIZE, MaskMode, NUM_MASK_PROTOS,
    PROTO_SIZE, Postprocessor, RawFrame, SegCandidate, apply_pose_bbox_fallback,
    letterbox_geometry, model_to_source_x, model_to_source_y, shape_mask_for_mode,
};

const LETTERBOX_PAD_VAL: f32 = 114.0 / 255.0;

#[derive(Debug, Clone, Copy)]
struct UpsampleRun {
    px0: usize,
    px1_i: usize,
    sx_start: usize,
    sx_end: usize,
}

/// Reports the active CPU SIMD instruction set compiled/detected on this host.
pub fn active_simd_isa() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "neon"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            "avx2"
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            "ssse3"
        } else {
            "sse2"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

/// SIMD CPU postprocessor with reusable scratch buffers to minimize frame allocations
/// and reserve GPU compute on edge devices exclusively for AI models.
pub struct CpuSimdPostprocessor {
    proto_roi: Vec<f32>,
    raw_mask: Vec<u8>,
    horiz_mask: Vec<u8>,
    horiz_scratch_a: Vec<u8>,
    horiz_scratch_b: Vec<u8>,
    prefix_mask: Vec<u8>,
    suffix_mask: Vec<u8>,
    dilated_mask: Vec<u8>,
    cached_letterbox_dims: (u32, u32),
    x_lut: Vec<usize>,
    cached_upsample_key: (u32, u32, u32),
    wx_lut: Vec<f32>,
    upsample_runs: Vec<UpsampleRun>,
}

impl Default for CpuSimdPostprocessor {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuSimdPostprocessor {
    pub fn new() -> Self {
        Self {
            proto_roi: vec![0.0_f32; PROTO_SIZE * PROTO_SIZE],
            raw_mask: Vec::new(),
            horiz_mask: Vec::new(),
            horiz_scratch_a: Vec::new(),
            horiz_scratch_b: Vec::new(),
            prefix_mask: Vec::new(),
            suffix_mask: Vec::new(),
            dilated_mask: Vec::new(),
            cached_letterbox_dims: (0, 0),
            x_lut: Vec::new(),
            cached_upsample_key: (0, 0, 0),
            wx_lut: Vec::new(),
            upsample_runs: Vec::new(),
        }
    }

    fn ensure_letterbox_lut(&mut self, src_w: u32, src_h: u32, new_w: u32, scale: f32) {
        if self.cached_letterbox_dims == (src_w, src_h) && self.x_lut.len() == new_w as usize {
            return;
        }
        self.x_lut.clear();
        self.x_lut.extend((0..new_w).map(|dx| {
            let sx = (((dx as f32 + 0.5) / scale) - 0.5)
                .round()
                .clamp(0.0, (src_w.max(1) - 1) as f32) as usize;
            sx * 3
        }));
        self.cached_letterbox_dims = (src_w, src_h);
    }

    fn ensure_upsample_runs(&mut self, w: usize, pad_x: u32, scale: f32) {
        let key = (w as u32, pad_x, scale.to_bits());
        if self.cached_upsample_key == key && self.wx_lut.len() == w {
            return;
        }
        let proto_scale = PROTO_SIZE as f32 / MODEL_SIZE as f32;
        self.wx_lut.clear();
        self.upsample_runs.clear();
        self.wx_lut.reserve(w);

        for sx in 0..w {
            let px_f = ((sx as f32 + 0.5) * scale + pad_x as f32) * proto_scale - 0.5;
            let px0 = px_f.floor().clamp(0.0, (PROTO_SIZE - 1) as f32) as usize;
            let px1_i = (px0 + 1).min(PROTO_SIZE - 1);
            let wx = (px_f - px0 as f32).clamp(0.0, 1.0);
            self.wx_lut.push(wx);

            if let Some(last) = self.upsample_runs.last_mut() {
                if last.px0 == px0 && last.px1_i == px1_i && last.sx_end == sx {
                    last.sx_end = sx + 1;
                    continue;
                }
            }
            self.upsample_runs.push(UpsampleRun {
                px0,
                px1_i,
                sx_start: sx,
                sx_end: sx + 1,
            });
        }
        self.cached_upsample_key = key;
    }

    fn ensure_mask_buffers(&mut self, pixels: usize, w: usize) {
        if self.raw_mask.len() < pixels {
            self.raw_mask.resize(pixels, 0);
        }
        if self.horiz_mask.len() < pixels {
            self.horiz_mask.resize(pixels, 0);
        }
        if self.prefix_mask.len() < pixels {
            self.prefix_mask.resize(pixels, 0);
        }
        if self.suffix_mask.len() < pixels {
            self.suffix_mask.resize(pixels, 0);
        }
        if self.dilated_mask.len() < pixels {
            self.dilated_mask.resize(pixels, 0);
        }
        if self.horiz_scratch_a.len() < w {
            self.horiz_scratch_a.resize(w, 0);
        }
        if self.horiz_scratch_b.len() < w {
            self.horiz_scratch_b.resize(w, 0);
        }
    }

    fn synthesize_person_mask_into(
        &mut self,
        candidates: &[SegCandidate],
        seg_protos: &[f32],
        tensor: &InputTensor,
        mask_threshold: f32,
    ) {
        let w = tensor.src_width as usize;
        let h = tensor.src_height as usize;
        let pixels = w * h;
        self.raw_mask[..pixels].fill(0);

        let proto_plane = PROTO_SIZE * PROTO_SIZE;
        if candidates.is_empty() || seg_protos.len() < NUM_MASK_PROTOS * proto_plane || w == 0 || h == 0
        {
            return;
        }

        self.ensure_upsample_runs(w, tensor.pad_x, tensor.scale);
        let proto_scale = PROTO_SIZE as f32 / MODEL_SIZE as f32;
        let mut interp_row = [0.0_f32; PROTO_SIZE];

        for cand in candidates {
            let bx1 = model_to_source_x(cand.bbox.x1, tensor.pad_x, tensor.scale, tensor.src_width)
                .floor() as usize;
            let by1 = model_to_source_y(cand.bbox.y1, tensor.pad_y, tensor.scale, tensor.src_height)
                .floor() as usize;
            let bx2 = model_to_source_x(cand.bbox.x2, tensor.pad_x, tensor.scale, tensor.src_width)
                .ceil() as usize;
            let by2 = model_to_source_y(cand.bbox.y2, tensor.pad_y, tensor.scale, tensor.src_height)
                .ceil() as usize;

            let bx2 = bx2.min(w);
            let by2 = by2.min(h);
            if bx1 >= bx2 || by1 >= by2 {
                continue;
            }

            let first_py_f =
                ((by1 as f32 + 0.5) * tensor.scale + tensor.pad_y as f32) * proto_scale - 0.5;
            let last_py_f =
                (((by2 - 1) as f32 + 0.5) * tensor.scale + tensor.pad_y as f32) * proto_scale - 0.5;
            let run_py0 = first_py_f.floor().clamp(0.0, (PROTO_SIZE - 1) as f32) as usize;
            let run_py1 =
                (last_py_f.floor().clamp(0.0, (PROTO_SIZE - 1) as f32) as usize + 1).min(PROTO_SIZE - 1);

            let first_px0 = self
                .upsample_runs
                .iter()
                .find(|r| r.sx_end > bx1)
                .map(|r| r.px0)
                .unwrap_or(0);
            let last_px1 = self
                .upsample_runs
                .iter()
                .rfind(|r| r.sx_start < bx2)
                .map(|r| r.px1_i)
                .unwrap_or(PROTO_SIZE - 1);

            let px1 = ((cand.bbox.x1 * proto_scale).floor() as i32 - 1)
                .clamp(0, (PROTO_SIZE - 1) as i32) as usize;
            let py1 = ((cand.bbox.y1 * proto_scale).floor() as i32 - 1)
                .clamp(0, (PROTO_SIZE - 1) as i32) as usize;
            let px2 = ((cand.bbox.x2 * proto_scale).ceil() as i32 + 1)
                .clamp(0, PROTO_SIZE as i32) as usize;
            let py2 = ((cand.bbox.y2 * proto_scale).ceil() as i32 + 1)
                .clamp(0, PROTO_SIZE as i32) as usize;

            let px1 = px1.min(first_px0);
            let px2 = px2.max(last_px1 + 1).min(PROTO_SIZE);
            let py1 = py1.min(run_py0);
            let py2 = py2.max(run_py1 + 1).min(PROTO_SIZE);

            eval_proto_roi_simd(&cand.coeffs, seg_protos, &mut self.proto_roi, px1, py1, px2, py2);

            let roi_cols = px1..px2;
            for sy in by1..by2 {
                let py_f = ((sy as f32 + 0.5) * tensor.scale + tensor.pad_y as f32) * proto_scale - 0.5;
                let py0 = py_f.floor().clamp(0.0, (PROTO_SIZE - 1) as f32) as usize;
                let py1_i = (py0 + 1).min(PROTO_SIZE - 1);
                let wy = (py_f - py0 as f32).clamp(0.0, 1.0);

                let row0 = &self.proto_roi[py0 * PROTO_SIZE..py0 * PROTO_SIZE + PROTO_SIZE];
                let row1 = &self.proto_roi[py1_i * PROTO_SIZE..py1_i * PROTO_SIZE + PROTO_SIZE];
                lerp_f32_slice(
                    &row0[roi_cols.clone()],
                    &row1[roi_cols.clone()],
                    wy,
                    &mut interp_row[roi_cols.clone()],
                );

                let mask_row = &mut self.raw_mask[sy * w..(sy + 1) * w];
                for run in &self.upsample_runs {
                    if run.sx_end <= bx1 {
                        continue;
                    }
                    if run.sx_start >= bx2 {
                        break;
                    }
                    let s0 = run.sx_start.max(bx1);
                    let s1 = run.sx_end.min(bx2);
                    let a = interp_row[run.px0];
                    let b = interp_row[run.px1_i];
                    let min_ab = a.min(b);
                    let max_ab = a.max(b);
                    if min_ab >= mask_threshold + 1e-5 {
                        mask_row[s0..s1].fill(1);
                    } else if max_ab < mask_threshold - 1e-5 {
                        continue;
                    } else {
                        let diff = b - a;
                        for (dst, &wx) in mask_row[s0..s1].iter_mut().zip(&self.wx_lut[s0..s1]) {
                            if a + wx * diff >= mask_threshold {
                                *dst = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    fn dilate_mask_into(&mut self, w: usize, h: usize, radius: u32) {
        let pixels = w * h;
        if w == 0 || h == 0 || radius == 0 {
            self.dilated_mask[..pixels].copy_from_slice(&self.raw_mask[..pixels]);
            return;
        }

        let r = radius as usize;
        let span = r.min(w - 1);

        // Pass 1: Horizontal 1D dilation over non-empty rows via O(log2(r)) SIMD shift-OR.
        for y in 0..h {
            let row_off = y * w;
            let src_row = &self.raw_mask[row_off..row_off + w];
            let out_row = &mut self.horiz_mask[row_off..row_off + w];
            if !slice_has_nonzero(src_row) {
                out_row.fill(0);
                continue;
            }
            if span == 0 {
                out_row.copy_from_slice(src_row);
                continue;
            }

            self.horiz_scratch_a[..w].copy_from_slice(src_row);
            let mut a_active = true;

            // Left shift-OR covering offsets [0..=+span]
            let mut rem = span;
            let mut step = 1usize;
            while rem > 0 {
                let s = step.min(rem);
                if a_active {
                    let s_a = &self.horiz_scratch_a[..w];
                    let d_b = &mut self.horiz_scratch_b[..w];
                    d_b[w - s..w].copy_from_slice(&s_a[w - s..w]);
                    or_slices(&s_a[..w - s], &s_a[s..w], &mut d_b[..w - s]);
                } else {
                    let s_b = &self.horiz_scratch_b[..w];
                    let d_a = &mut self.horiz_scratch_a[..w];
                    d_a[w - s..w].copy_from_slice(&s_b[w - s..w]);
                    or_slices(&s_b[..w - s], &s_b[s..w], &mut d_a[..w - s]);
                }
                a_active = !a_active;
                rem -= s;
                step <<= 1;
            }

            // Right shift-OR covering offsets [-span..=0] so combined window is [-span..=+span]
            rem = span;
            step = 1usize;
            while rem > 0 {
                let s = step.min(rem);
                if a_active {
                    let s_a = &self.horiz_scratch_a[..w];
                    let d_b = &mut self.horiz_scratch_b[..w];
                    d_b[..s].copy_from_slice(&s_a[..s]);
                    or_slices(&s_a[s..w], &s_a[..w - s], &mut d_b[s..w]);
                } else {
                    let s_b = &self.horiz_scratch_b[..w];
                    let d_a = &mut self.horiz_scratch_a[..w];
                    d_a[..s].copy_from_slice(&s_b[..s]);
                    or_slices(&s_b[s..w], &s_b[..w - s], &mut d_a[s..w]);
                }
                a_active = !a_active;
                rem -= s;
                step <<= 1;
            }

            if a_active {
                out_row.copy_from_slice(&self.horiz_scratch_a[..w]);
            } else {
                out_row.copy_from_slice(&self.horiz_scratch_b[..w]);
            }
        }

        // Pass 2: Exact van Herk / Gil-Werman vertical OR with block size 2*r + 1.
        let block_len = 2 * r + 1;
        let mut b_start = 0usize;
        while b_start < h {
            let b_end = (b_start + block_len).min(h);
            self.prefix_mask[b_start * w..(b_start + 1) * w]
                .copy_from_slice(&self.horiz_mask[b_start * w..(b_start + 1) * w]);
            for y in (b_start + 1)..b_end {
                let cur = &self.horiz_mask[y * w..(y + 1) * w];
                let (prev_part, cur_part) = self.prefix_mask.split_at_mut(y * w);
                let prev = &prev_part[(y - 1) * w..y * w];
                or_slices(prev, cur, &mut cur_part[..w]);
            }

            let last = b_end - 1;
            self.suffix_mask[last * w..(last + 1) * w]
                .copy_from_slice(&self.horiz_mask[last * w..(last + 1) * w]);
            for y in (b_start..last).rev() {
                let cur = &self.horiz_mask[y * w..(y + 1) * w];
                let (head_part, tail_part) = self.suffix_mask.split_at_mut((y + 1) * w);
                let next = &tail_part[..w];
                or_slices(next, cur, &mut head_part[y * w..(y + 1) * w]);
            }
            b_start = b_end;
        }

        let block0_end = block_len.min(h) - 1;
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            let out_row = &mut self.dilated_mask[y * w..(y + 1) * w];
            if lo == 0 && hi < block0_end {
                out_row.copy_from_slice(&self.prefix_mask[hi * w..(hi + 1) * w]);
            } else if hi == h - 1 && (lo / block_len == hi / block_len) {
                out_row.copy_from_slice(&self.suffix_mask[lo * w..(lo + 1) * w]);
            } else {
                or_slices(
                    &self.suffix_mask[lo * w..(lo + 1) * w],
                    &self.prefix_mask[hi * w..(hi + 1) * w],
                    out_row,
                );
            }
        }
    }
}

impl Postprocessor for CpuSimdPostprocessor {
    fn name(&self) -> &'static str {
        "cpu-simd"
    }

    fn letterbox_preprocess(&mut self, frame: &RawFrame) -> InputTensor {
        let (scale, new_w, new_h, pad_x, pad_y) = letterbox_geometry(frame.width, frame.height);
        let plane_len = (MODEL_SIZE * MODEL_SIZE) as usize;
        let mut tensor = vec![LETTERBOX_PAD_VAL; 3 * plane_len];

        let src = frame.data.as_slice();
        let expected_src_len = (frame.width * frame.height * 3) as usize;
        if src.len() >= expected_src_len && frame.width > 0 && frame.height > 0 {
            self.ensure_letterbox_lut(frame.width, frame.height, new_w, scale);
            let src_w = frame.width as usize;
            let src_h = frame.height.max(1);
            let dst_w = MODEL_SIZE as usize;

            let (r_plane, rest) = tensor.split_at_mut(plane_len);
            let (g_plane, b_plane) = rest.split_at_mut(plane_len);

            for dy in 0..new_h {
                let sy = (((dy as f32 + 0.5) / scale) - 0.5)
                    .round()
                    .clamp(0.0, (src_h - 1) as f32) as usize;
                let out_row = (dy + pad_y) as usize * dst_w + pad_x as usize;
                let src_row = sy * src_w * 3;
                let n = new_w as usize;

                letterbox_row_simd(
                    &src[src_row..src_row + src_w * 3],
                    &self.x_lut,
                    &mut r_plane[out_row..out_row + n],
                    &mut g_plane[out_row..out_row + n],
                    &mut b_plane[out_row..out_row + n],
                );
            }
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

        let w = frame.width as usize;
        let h = frame.height as usize;
        let pixels = w * h;
        if pixels == 0 || frame.data.len() < pixels * 3 {
            return Ok(0);
        }

        self.ensure_mask_buffers(pixels, w);
        if cfg.mask_mode == MaskMode::Face {
            self.dilated_mask[..pixels].fill(0);
            shape_mask_for_mode(&mut self.dilated_mask[..pixels], tensor, detections, cfg);
        } else {
            self.synthesize_person_mask_into(
                detections.seg_candidates,
                detections.seg_protos,
                tensor,
                cfg.mask_threshold,
            );
            apply_pose_bbox_fallback(&mut self.raw_mask[..pixels], detections.pose_detections, tensor);
            self.dilate_mask_into(w, h, cfg.mask_dilation_px);
            if cfg.mask_mode != MaskMode::All {
                shape_mask_for_mode(&mut self.dilated_mask[..pixels], tensor, detections, cfg);
            }
        }

        let masked = apply_mask_and_count_simd(
            &mut frame.data.as_mut_slice()[..pixels * 3],
            &self.dilated_mask[..pixels],
            pixels,
        );
        Ok(masked)
    }
}

fn letterbox_row_simd(
    src_slice: &[u8],
    x_lut: &[usize],
    r_dst: &mut [f32],
    g_dst: &mut [f32],
    b_dst: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { letterbox_row_neon(src_slice, x_lut, r_dst, g_dst, b_dst) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: checked AVX2 runtime availability above.
            unsafe { letterbox_row_avx2(src_slice, x_lut, r_dst, g_dst, b_dst) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let inv_255 = 1.0_f32 / 255.0_f32;
        for (dx, &sx3) in x_lut.iter().enumerate() {
            r_dst[dx] = src_slice[sx3] as f32 * inv_255;
            g_dst[dx] = src_slice[sx3 + 1] as f32 * inv_255;
            b_dst[dx] = src_slice[sx3 + 2] as f32 * inv_255;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn letterbox_row_neon(
    src_slice: &[u8],
    x_lut: &[usize],
    r_dst: &mut [f32],
    g_dst: &mut [f32],
    b_dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let inv_255 = 1.0_f32 / 255.0_f32;
    let v_inv = vdupq_n_f32(inv_255);
    let n = x_lut.len();
    let mut dx = 0usize;
    while dx + 4 <= n {
        let s0 = x_lut[dx];
        let s1 = x_lut[dx + 1];
        let s2 = x_lut[dx + 2];
        let s3 = x_lut[dx + 3];
        let r_arr = [
            src_slice[s0] as u32,
            src_slice[s1] as u32,
            src_slice[s2] as u32,
            src_slice[s3] as u32,
        ];
        let g_arr = [
            src_slice[s0 + 1] as u32,
            src_slice[s1 + 1] as u32,
            src_slice[s2 + 1] as u32,
            src_slice[s3 + 1] as u32,
        ];
        let b_arr = [
            src_slice[s0 + 2] as u32,
            src_slice[s1 + 2] as u32,
            src_slice[s2 + 2] as u32,
            src_slice[s3 + 2] as u32,
        ];
        // SAFETY: `r_arr`, `g_arr`, `b_arr` are 4-element u32 stack arrays and destinations hold >= 4 floats.
        unsafe {
            let vr = vmulq_f32(vcvtq_f32_u32(vld1q_u32(r_arr.as_ptr())), v_inv);
            let vg = vmulq_f32(vcvtq_f32_u32(vld1q_u32(g_arr.as_ptr())), v_inv);
            let vb = vmulq_f32(vcvtq_f32_u32(vld1q_u32(b_arr.as_ptr())), v_inv);
            vst1q_f32(r_dst.as_mut_ptr().add(dx), vr);
            vst1q_f32(g_dst.as_mut_ptr().add(dx), vg);
            vst1q_f32(b_dst.as_mut_ptr().add(dx), vb);
        }
        dx += 4;
    }
    while dx < n {
        let sx3 = x_lut[dx];
        r_dst[dx] = src_slice[sx3] as f32 * inv_255;
        g_dst[dx] = src_slice[sx3 + 1] as f32 * inv_255;
        b_dst[dx] = src_slice[sx3 + 2] as f32 * inv_255;
        dx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn letterbox_row_avx2(
    src_slice: &[u8],
    x_lut: &[usize],
    r_dst: &mut [f32],
    g_dst: &mut [f32],
    b_dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let inv_255 = 1.0_f32 / 255.0_f32;
    let v_inv = _mm256_set1_ps(inv_255);
    let n = x_lut.len();
    let mut dx = 0usize;
    while dx + 8 <= n {
        let mut r_arr = [0i32; 8];
        let mut g_arr = [0i32; 8];
        let mut b_arr = [0i32; 8];
        for lane in 0..8 {
            let sx3 = x_lut[dx + lane];
            r_arr[lane] = src_slice[sx3] as i32;
            g_arr[lane] = src_slice[sx3 + 1] as i32;
            b_arr[lane] = src_slice[sx3 + 2] as i32;
        }
        // SAFETY: stack arrays have 8 i32 elements and destination slices hold >= 8 floats.
        unsafe {
            let vr = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_loadu_si256(r_arr.as_ptr() as *const __m256i)),
                v_inv,
            );
            let vg = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_loadu_si256(g_arr.as_ptr() as *const __m256i)),
                v_inv,
            );
            let vb = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_loadu_si256(b_arr.as_ptr() as *const __m256i)),
                v_inv,
            );
            _mm256_storeu_ps(r_dst.as_mut_ptr().add(dx), vr);
            _mm256_storeu_ps(g_dst.as_mut_ptr().add(dx), vg);
            _mm256_storeu_ps(b_dst.as_mut_ptr().add(dx), vb);
        }
        dx += 8;
    }
    while dx < n {
        let sx3 = x_lut[dx];
        r_dst[dx] = src_slice[sx3] as f32 * inv_255;
        g_dst[dx] = src_slice[sx3 + 1] as f32 * inv_255;
        b_dst[dx] = src_slice[sx3 + 2] as f32 * inv_255;
        dx += 1;
    }
}

fn eval_proto_roi_simd(
    coeffs: &[f32; NUM_MASK_PROTOS],
    seg_protos: &[f32],
    proto_roi: &mut [f32],
    px1: usize,
    py1: usize,
    px2: usize,
    py2: usize,
) {
    let proto_plane = PROTO_SIZE * PROTO_SIZE;
    for py in py1..py2 {
        proto_roi[py * PROTO_SIZE + px1..py * PROTO_SIZE + px2].fill(0.0);
    }

    for (c, &coeff) in coeffs.iter().enumerate() {
        if coeff == 0.0 {
            continue;
        }
        let plane = &seg_protos[c * proto_plane..(c + 1) * proto_plane];
        for py in py1..py2 {
            let row_off = py * PROTO_SIZE;
            fmadd_scalar_slice(
                coeff,
                &plane[row_off + px1..row_off + px2],
                &mut proto_roi[row_off + px1..row_off + px2],
            );
        }
    }

    for py in py1..py2 {
        let row_off = py * PROTO_SIZE;
        for px in px1..px2 {
            let v = proto_roi[row_off + px];
            proto_roi[row_off + px] = 1.0_f32 / (1.0_f32 + (-v).exp());
        }
    }
}

fn fmadd_scalar_slice(coeff: f32, src: &[f32], acc: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is guaranteed on aarch64 and slices have equal length.
        unsafe { fmadd_scalar_neon(coeff, src, acc) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: checked AVX2 runtime availability above and slices have equal length.
            unsafe { fmadd_scalar_avx2(coeff, src, acc) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (a, &s) in acc.iter_mut().zip(src) {
            *a += coeff * s;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fmadd_scalar_neon(coeff: f32, src: &[f32], acc: &mut [f32]) {
    use std::arch::aarch64::*;
    let vc = vdupq_n_f32(coeff);
    let n = acc.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` ensures valid unaligned loads/stores on both slices.
        unsafe {
            let va = vld1q_f32(acc.as_ptr().add(i));
            let vs = vld1q_f32(src.as_ptr().add(i));
            let res = vaddq_f32(va, vmulq_f32(vc, vs));
            vst1q_f32(acc.as_mut_ptr().add(i), res);
        }
        i += 4;
    }
    while i < n {
        acc[i] += coeff * src[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fmadd_scalar_avx2(coeff: f32, src: &[f32], acc: &mut [f32]) {
    use std::arch::x86_64::*;
    let vc = _mm256_set1_ps(coeff);
    let n = acc.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` ensures valid unaligned loads/stores on both slices.
        unsafe {
            let va = _mm256_loadu_ps(acc.as_ptr().add(i));
            let vs = _mm256_loadu_ps(src.as_ptr().add(i));
            let res = _mm256_add_ps(va, _mm256_mul_ps(vc, vs));
            _mm256_storeu_ps(acc.as_mut_ptr().add(i), res);
        }
        i += 8;
    }
    while i < n {
        acc[i] += coeff * src[i];
        i += 1;
    }
}

fn lerp_f32_slice(a: &[f32], b: &[f32], t: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is guaranteed on aarch64 and slices have equal length.
        unsafe { lerp_f32_neon(a, b, t, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: checked AVX2 runtime availability above and slices have equal length.
            unsafe { lerp_f32_avx2(a, b, t, out) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for ((d, &va), &vb) in out.iter_mut().zip(a).zip(b) {
            *d = va + t * (vb - va);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn lerp_f32_neon(a: &[f32], b: &[f32], t: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let vt = vdupq_n_f32(t);
    let n = out.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` ensures valid unaligned loads/stores on all three slices.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            let diff = vsubq_f32(vb, va);
            let res = vaddq_f32(va, vmulq_f32(vt, diff));
            vst1q_f32(out.as_mut_ptr().add(i), res);
        }
        i += 4;
    }
    while i < n {
        out[i] = a[i] + t * (b[i] - a[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lerp_f32_avx2(a: &[f32], b: &[f32], t: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let vt = _mm256_set1_ps(t);
    let n = out.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` ensures valid unaligned loads/stores on all three slices.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            let diff = _mm256_sub_ps(vb, va);
            let res = _mm256_add_ps(va, _mm256_mul_ps(vt, diff));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        }
        i += 8;
    }
    while i < n {
        out[i] = a[i] + t * (b[i] - a[i]);
        i += 1;
    }
}

fn slice_has_nonzero(data: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is guaranteed on aarch64.
        return unsafe { slice_has_nonzero_neon(data) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: checked AVX2 runtime availability above.
            return unsafe { slice_has_nonzero_avx2(data) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        data.iter().any(|&v| v != 0)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn slice_has_nonzero_neon(data: &[u8]) -> bool {
    use std::arch::aarch64::*;
    let n = data.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` ensures a valid 16-byte load.
        let v = unsafe { vld1q_u8(data.as_ptr().add(i)) };
        if vmaxvq_u8(v) != 0 {
            return true;
        }
        i += 16;
    }
    data[i..].iter().any(|&v| v != 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn slice_has_nonzero_avx2(data: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let n = data.len();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` ensures a valid 32-byte load.
        let v = unsafe { _mm256_loadu_si256(data.as_ptr().add(i) as *const __m256i) };
        if _mm256_testz_si256(v, v) == 0 {
            return true;
        }
        i += 32;
    }
    data[i..].iter().any(|&v| v != 0)
}

fn or_slices(a: &[u8], b: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is guaranteed on aarch64 and slices share length bounds.
        unsafe { or_slices_neon(a, b, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: checked AVX2 runtime availability above.
            unsafe { or_slices_avx2(a, b, out) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for ((d, &va), &vb) in out.iter_mut().zip(a).zip(b) {
            *d = va | vb;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn or_slices_neon(a: &[u8], b: &[u8], out: &mut [u8]) {
    use std::arch::aarch64::*;
    let n = out.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` ensures valid 16-byte loads/stores.
        unsafe {
            let va = vld1q_u8(a.as_ptr().add(i));
            let vb = vld1q_u8(b.as_ptr().add(i));
            vst1q_u8(out.as_mut_ptr().add(i), vorrq_u8(va, vb));
        }
        i += 16;
    }
    while i < n {
        out[i] = a[i] | b[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn or_slices_avx2(a: &[u8], b: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` ensures valid 32-byte loads/stores.
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, _mm256_or_si256(va, vb));
        }
        i += 32;
    }
    while i < n {
        out[i] = a[i] | b[i];
        i += 1;
    }
}

pub fn apply_mask_and_count_simd(rgb: &mut [u8], mask: &[u8], pixels: usize) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; lengths are checked inside helper.
        unsafe { return apply_mask_and_count_neon(rgb, mask, pixels) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 runtime availability verified above.
            unsafe { return apply_mask_and_count_ssse3(rgb, mask, pixels) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        apply_mask_and_count_scalar(rgb, mask, pixels)
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn apply_mask_and_count_scalar(rgb: &mut [u8], mask: &[u8], pixels: usize) -> usize {
    let mut count = 0usize;
    for (idx, &fg) in mask.iter().take(pixels).enumerate() {
        if fg != 0 {
            count += 1;
            let base = idx * 3;
            rgb[base] = ANON_RGB[0];
            rgb[base + 1] = ANON_RGB[1];
            rgb[base + 2] = ANON_RGB[2];
        }
    }
    count
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn apply_mask_and_count_neon(rgb: &mut [u8], mask: &[u8], pixels: usize) -> usize {
    use std::arch::aarch64::*;
    if rgb.len() < pixels * 3 || mask.len() < pixels {
        return 0;
    }

    let v_zero = vdupq_n_u8(0);
    let v_anon = vdupq_n_u8(ANON_RGB[0]);
    let mut count = 0usize;
    let mut idx = 0usize;

    while idx + 16 <= pixels {
        // SAFETY: `idx + 16 <= pixels` ensures 16 mask bytes and 48 RGB bytes are in bounds.
        unsafe {
            let m = vld1q_u8(mask.as_ptr().add(idx));
            let cond = vcgtq_u8(m, v_zero);
            if vmaxvq_u8(cond) != 0 {
                let ones = vaddvq_u8(vshrq_n_u8(cond, 7)) as usize;
                count += ones;
                let rgb_ptr = rgb.as_mut_ptr().add(idx * 3);
                if ones == 16 {
                    vst1q_u8(rgb_ptr, v_anon);
                    vst1q_u8(rgb_ptr.add(16), v_anon);
                    vst1q_u8(rgb_ptr.add(32), v_anon);
                } else {
                    let px = vld3q_u8(rgb_ptr);
                    let out = uint8x16x3_t(
                        vbslq_u8(cond, v_anon, px.0),
                        vbslq_u8(cond, v_anon, px.1),
                        vbslq_u8(cond, v_anon, px.2),
                    );
                    vst3q_u8(rgb_ptr, out);
                }
            }
        }
        idx += 16;
    }

    while idx < pixels {
        if mask[idx] != 0 {
            count += 1;
            let base = idx * 3;
            rgb[base] = ANON_RGB[0];
            rgb[base + 1] = ANON_RGB[1];
            rgb[base + 2] = ANON_RGB[2];
        }
        idx += 1;
    }

    count
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn apply_mask_and_count_ssse3(rgb: &mut [u8], mask: &[u8], pixels: usize) -> usize {
    use std::arch::x86_64::*;
    if rgb.len() < pixels * 3 || mask.len() < pixels {
        return 0;
    }

    let v_zero = _mm_setzero_si128();
    let v_all_ff = _mm_set1_epi8(-1);
    let v_anon = _mm_set1_epi8(ANON_RGB[0] as i8);
    let shuf0 = _mm_setr_epi8(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
    let shuf1 = _mm_setr_epi8(5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
    let shuf2 = _mm_setr_epi8(10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15);

    let mut count = 0usize;
    let mut idx = 0usize;

    while idx + 16 <= pixels {
        // SAFETY: `idx + 16 <= pixels` ensures 16 mask bytes and 48 RGB bytes are in bounds.
        unsafe {
            let m = _mm_loadu_si128(mask.as_ptr().add(idx) as *const __m128i);
            let cond = _mm_andnot_si128(_mm_cmpeq_epi8(m, v_zero), v_all_ff);
            let bits = _mm_movemask_epi8(cond) as u32;
            if bits != 0 {
                let rgb_ptr = rgb.as_mut_ptr().add(idx * 3);
                if bits == 0xFFFF {
                    count += 16;
                    _mm_storeu_si128(rgb_ptr as *mut __m128i, v_anon);
                    _mm_storeu_si128(rgb_ptr.add(16) as *mut __m128i, v_anon);
                    _mm_storeu_si128(rgb_ptr.add(32) as *mut __m128i, v_anon);
                } else {
                    count += bits.count_ones() as usize;
                    let m0 = _mm_shuffle_epi8(cond, shuf0);
                    let m1 = _mm_shuffle_epi8(cond, shuf1);
                    let m2 = _mm_shuffle_epi8(cond, shuf2);

                    let r0 = _mm_loadu_si128(rgb_ptr as *const __m128i);
                    let r1 = _mm_loadu_si128(rgb_ptr.add(16) as *const __m128i);
                    let r2 = _mm_loadu_si128(rgb_ptr.add(32) as *const __m128i);

                    let o0 = _mm_or_si128(_mm_and_si128(m0, v_anon), _mm_andnot_si128(m0, r0));
                    let o1 = _mm_or_si128(_mm_and_si128(m1, v_anon), _mm_andnot_si128(m1, r1));
                    let o2 = _mm_or_si128(_mm_and_si128(m2, v_anon), _mm_andnot_si128(m2, r2));

                    _mm_storeu_si128(rgb_ptr as *mut __m128i, o0);
                    _mm_storeu_si128(rgb_ptr.add(16) as *mut __m128i, o1);
                    _mm_storeu_si128(rgb_ptr.add(32) as *mut __m128i, o2);
                }
            }
        }
        idx += 16;
    }

    while idx < pixels {
        if mask[idx] != 0 {
            count += 1;
            let base = idx * 3;
            rgb[base] = ANON_RGB[0];
            rgb[base + 1] = ANON_RGB[1];
            rgb[base + 2] = ANON_RGB[2];
        }
        idx += 1;
    }

    count
}

/// Converts packed RGBA/RGBx rows to tightly packed RGB24 using NEON or SSSE3 SIMD.
pub fn rgba_to_rgb_simd(rgba: &[u8], width: u32, height: u32, stride: usize) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let row_rgb = w * 3;
    let mut out = vec![0u8; row_rgb * h];
    let row_rgba_min = w * 4;

    for y in 0..h {
        let s_off = y * stride;
        let d_off = y * row_rgb;
        if s_off + row_rgba_min > rgba.len() {
            break;
        }
        rgba_row_to_rgb(&rgba[s_off..s_off + row_rgba_min], &mut out[d_off..d_off + row_rgb], w);
    }
    out
}

fn rgba_row_to_rgb(src: &[u8], dst: &mut [u8], w: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is guaranteed on aarch64.
        unsafe { rgba_row_to_rgb_neon(src, dst, w) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 runtime availability verified above.
            unsafe { rgba_row_to_rgb_ssse3(src, dst, w) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for x in 0..w {
            let s = x * 4;
            let d = x * 3;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
            dst[d + 2] = src[s + 2];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rgba_row_to_rgb_neon(src: &[u8], dst: &mut [u8], w: usize) {
    use std::arch::aarch64::*;
    let mut x = 0usize;
    while x + 16 <= w {
        // SAFETY: 64 RGBA bytes read and 48 RGB bytes written within bounds.
        unsafe {
            let px = vld4q_u8(src.as_ptr().add(x * 4));
            vst3q_u8(dst.as_mut_ptr().add(x * 3), uint8x16x3_t(px.0, px.1, px.2));
        }
        x += 16;
    }
    while x < w {
        let s = x * 4;
        let d = x * 3;
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
        x += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn rgba_row_to_rgb_ssse3(src: &[u8], dst: &mut [u8], w: usize) {
    use std::arch::x86_64::*;
    let shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    let mut x = 0usize;
    while x + 16 <= w {
        // SAFETY: 64 RGBA bytes read and 48 RGB bytes written within bounds.
        unsafe {
            let s0 = _mm_loadu_si128(src.as_ptr().add(x * 4) as *const __m128i);
            let s1 = _mm_loadu_si128(src.as_ptr().add(x * 4 + 16) as *const __m128i);
            let s2 = _mm_loadu_si128(src.as_ptr().add(x * 4 + 32) as *const __m128i);
            let s3 = _mm_loadu_si128(src.as_ptr().add(x * 4 + 48) as *const __m128i);

            let c0 = _mm_shuffle_epi8(s0, shuf);
            let c1 = _mm_shuffle_epi8(s1, shuf);
            let c2 = _mm_shuffle_epi8(s2, shuf);
            let c3 = _mm_shuffle_epi8(s3, shuf);

            let out0 = _mm_or_si128(c0, _mm_slli_si128::<12>(c1));
            let out1 = _mm_or_si128(_mm_srli_si128::<4>(c1), _mm_slli_si128::<8>(c2));
            let out2 = _mm_or_si128(_mm_srli_si128::<8>(c2), _mm_slli_si128::<4>(c3));

            _mm_storeu_si128(dst.as_mut_ptr().add(x * 3) as *mut __m128i, out0);
            _mm_storeu_si128(dst.as_mut_ptr().add(x * 3 + 16) as *mut __m128i, out1);
            _mm_storeu_si128(dst.as_mut_ptr().add(x * 3 + 32) as *mut __m128i, out2);
        }
        x += 16;
    }
    while x < w {
        let s = x * 4;
        let d = x * 3;
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
        x += 1;
    }
}

/// Converts tightly packed RGB24 rows to RGBA (`alpha = 255`) using NEON or SSSE3 SIMD.
pub fn rgb_to_rgba_simd(rgb: &[u8], width: u32, height: u32, dst: &mut [u8], dst_stride: usize) {
    let w = width as usize;
    let h = height as usize;
    let row_rgb = w * 3;
    let row_rgba_min = w * 4;

    for y in 0..h {
        let s_off = y * row_rgb;
        let d_off = y * dst_stride;
        if s_off + row_rgb > rgb.len() || d_off + row_rgba_min > dst.len() {
            break;
        }
        rgb_row_to_rgba(&rgb[s_off..s_off + row_rgb], &mut dst[d_off..d_off + row_rgba_min], w);
    }
}

fn rgb_row_to_rgba(src: &[u8], dst: &mut [u8], w: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is guaranteed on aarch64.
        unsafe { rgb_row_to_rgba_neon(src, dst, w) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 runtime availability verified above.
            unsafe { rgb_row_to_rgba_ssse3(src, dst, w) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for x in 0..w {
            let s = x * 3;
            let d = x * 4;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
            dst[d + 2] = src[s + 2];
            dst[d + 3] = 255;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rgb_row_to_rgba_neon(src: &[u8], dst: &mut [u8], w: usize) {
    use std::arch::aarch64::*;
    let v_alpha = vdupq_n_u8(255);
    let mut x = 0usize;
    while x + 16 <= w {
        // SAFETY: 48 RGB bytes read and 64 RGBA bytes written within bounds.
        unsafe {
            let px = vld3q_u8(src.as_ptr().add(x * 3));
            vst4q_u8(
                dst.as_mut_ptr().add(x * 4),
                uint8x16x4_t(px.0, px.1, px.2, v_alpha),
            );
        }
        x += 16;
    }
    while x < w {
        let s = x * 3;
        let d = x * 4;
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
        dst[d + 3] = 255;
        x += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn rgb_row_to_rgba_ssse3(src: &[u8], dst: &mut [u8], w: usize) {
    use std::arch::x86_64::*;
    let shuf = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let alpha = _mm_set1_epi32(0xFF00_0000_u32 as i32);
    let mut x = 0usize;
    while x + 16 <= w {
        // SAFETY: 48 RGB bytes read and 64 RGBA bytes written within bounds.
        unsafe {
            let in0 = _mm_loadu_si128(src.as_ptr().add(x * 3) as *const __m128i);
            let in1 = _mm_loadu_si128(src.as_ptr().add(x * 3 + 16) as *const __m128i);
            let in2 = _mm_loadu_si128(src.as_ptr().add(x * 3 + 32) as *const __m128i);

            let g0 = in0;
            let g1 = _mm_alignr_epi8::<12>(in1, in0);
            let g2 = _mm_alignr_epi8::<8>(in2, in1);
            let g3 = _mm_srli_si128::<4>(in2);

            let o0 = _mm_or_si128(_mm_shuffle_epi8(g0, shuf), alpha);
            let o1 = _mm_or_si128(_mm_shuffle_epi8(g1, shuf), alpha);
            let o2 = _mm_or_si128(_mm_shuffle_epi8(g2, shuf), alpha);
            let o3 = _mm_or_si128(_mm_shuffle_epi8(g3, shuf), alpha);

            _mm_storeu_si128(dst.as_mut_ptr().add(x * 4) as *mut __m128i, o0);
            _mm_storeu_si128(dst.as_mut_ptr().add(x * 4 + 16) as *mut __m128i, o1);
            _mm_storeu_si128(dst.as_mut_ptr().add(x * 4 + 32) as *mut __m128i, o2);
            _mm_storeu_si128(dst.as_mut_ptr().add(x * 4 + 48) as *mut __m128i, o3);
        }
        x += 16;
    }
    while x < w {
        let s = x * 3;
        let d = x * 4;
        dst[d] = src[s];
        dst[d + 1] = src[s + 1];
        dst[d + 2] = src[s + 2];
        dst[d + 3] = 255;
        x += 1;
    }
}
