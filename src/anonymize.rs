use std::time::Instant;

use anyhow::Result;
use clap::ValueEnum;
use serde::Serialize;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

pub const MODEL_SIZE: u32 = 640;
pub const NUM_ANCHORS: usize = 8400;
pub const NUM_MASK_PROTOS: usize = 32;
pub const PROTO_SIZE: usize = 160;
pub const NUM_COCO_CLASSES: usize = 80;
pub const NUM_KEYPOINTS: usize = 17;
pub const UPPER_BODY_KEYPOINTS: usize = 11;

pub const HAND_MODEL_SIZE: u32 = 224;
pub const NUM_HAND_LANDMARKS: usize = 21;
pub const MAX_HAND_CROPS_PER_FRAME: usize = 4;
pub const HAND_PRESENCE_THRESHOLD: f32 = 0.45;

pub const ANON_RGB: [u8; 3] = [128, 128, 128];
const LETTERBOX_PAD_VAL: f32 = 114.0 / 255.0;

pub const COCO_KEYPOINT_NAMES: [&str; NUM_KEYPOINTS] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

pub const HAND_LANDMARK_NAMES: [&str; NUM_HAND_LANDMARKS] = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
];

const COCO_SKELETON_EDGES: [(usize, usize); 19] = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
];

const HAND_SKELETON_EDGES: [(usize, usize); 23] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
];

/// Raw RGB24 frame held exclusively in volatile RAM and wiped on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub frame_id: u64,
    pub timestamp_ns: u64,
    pub data: Zeroizing<Vec<u8>>,
}

impl RawFrame {
    pub fn new(width: u32, height: u32, frame_id: u64, timestamp_ns: u64, data: Vec<u8>) -> Self {
        Self {
            width,
            height,
            frame_id,
            timestamp_ns,
            data: Zeroizing::new(data),
        }
    }
}

/// Letterboxed NCHW 1x3x640x640 f32 input tensor wiped on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct InputTensor {
    pub model_width: u32,
    pub model_height: u32,
    pub src_width: u32,
    pub src_height: u32,
    pub scale: f32,
    pub pad_x: u32,
    pub pad_y: u32,
    pub data: Zeroizing<Vec<f32>>,
}

/// Anonymized RGB24 output frame ready for RTSP encoding or audit inspection.
#[derive(Debug, Clone)]
pub struct AnonymizedFrame {
    pub width: u32,
    pub height: u32,
    pub frame_id: u64,
    pub timestamp_ns: u64,
    pub data: Vec<u8>,
}

/// Output bundle and per-frame timing/masking metrics from `process_frame`.
#[derive(Debug, Clone)]
pub struct ProcessOutcome {
    pub anonymized: AnonymizedFrame,
    pub telemetry: TelemetryFrame,
    pub infer_ms: u64,
    pub postproc_ms: u64,
    pub postproc_mode: &'static str,
    pub total_ms: u64,
    pub masked_pixels: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PostprocKind {
    Auto,
    CpuSimd,
    Cuda,
    CpuScalar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
#[repr(u8)]
pub enum MaskMode {
    /// Mask full person silhouettes (strict default).
    All = 0,
    /// Mask face/head and body (torso + legs) while keeping arms & hands visible.
    Body = 1,
    /// Mask face/head regions only.
    Face = 2,
}

impl MaskMode {
    pub fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::Body,
            2 => Self::Face,
            _ => Self::All,
        }
    }

    pub fn parse_strict(raw: &str) -> Option<Self> {
        match raw.trim() {
            "all" => Some(Self::All),
            "body" => Some(Self::Body),
            "face" => Some(Self::Face),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Body => "body",
            Self::Face => "face",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HandSide {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy)]
pub struct HandCropSpec {
    pub subject_index: usize,
    pub side: HandSide,
    pub palm_cx: f32,
    pub palm_cy: f32,
    pub crop_size: f32,
    pub right_x: f32,
    pub right_y: f32,
    pub down_x: f32,
    pub down_y: f32,
}

/// NHWC `1x224x224x3` f32 hand crop tensor wiped immediately on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct HandCropTensor {
    pub data: Zeroizing<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct HandRawOutput {
    /// 21 `(x, y, z)` coordinates in `[0.0, 224.0]` crop pixel coordinates.
    pub landmarks: [(f32, f32, f32); NUM_HAND_LANDMARKS],
    pub presence: f32,
}

#[derive(Debug, Clone)]
pub struct AnonymizeConfig {
    pub mask_dilation_px: u32,
    pub max_inference_ms: u64,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub mask_threshold: f32,
    pub mask_mode: MaskMode,
    pub enable_hands: bool,
}

impl Default for AnonymizeConfig {
    fn default() -> Self {
        Self {
            mask_dilation_px: 8,
            max_inference_ms: 33,
            conf_threshold: 0.35,
            iou_threshold: 0.45,
            mask_threshold: 0.50,
            mask_mode: MaskMode::All,
            enable_hands: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct RawOutputs {
    /// YOLOv8n-seg detection head `[1, 116, 8400]` flattened row-major.
    pub seg_boxes: Vec<f32>,
    /// YOLOv8n-seg mask prototypes `[1, 32, 160, 160]` flattened row-major.
    pub seg_protos: Vec<f32>,
    /// YOLOv8n-pose detection head `[1, 56, 8400]` flattened row-major.
    pub pose_boxes: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SegCandidate {
    pub bbox: BBox,
    pub coeffs: [f32; NUM_MASK_PROTOS],
}

#[derive(Debug, Clone)]
pub struct PoseDetection {
    pub bbox: BBox,
    /// `(x, y, conf)` in letterboxed `640x640` pixel coordinates.
    pub keypoints_model: [(f32, f32, f32); NUM_KEYPOINTS],
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct Keypoint {
    pub name: &'static str,
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct HandTelemetry {
    pub side: HandSide,
    pub confidence: f32,
    pub landmarks: Vec<Keypoint>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SubjectTelemetry {
    pub subject_index: usize,
    pub upper_body: Vec<Keypoint>,
    pub full_body: Vec<Keypoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hands: Vec<HandTelemetry>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct TelemetryFrame {
    pub frame_id: u64,
    pub timestamp_ns: u64,
    pub infer_ms: u64,
    #[serde(default)]
    pub postproc_ms: u64,
    pub total_ms: u64,
    pub masked_pixels: usize,
    pub mask_mode: MaskMode,
    pub subject_count: usize,
    pub subjects: Vec<SubjectTelemetry>,
}

/// Decoded detections and hand landmarks passed into a `Postprocessor`.
pub struct FrameDetections<'a> {
    pub seg_candidates: &'a [SegCandidate],
    pub seg_protos: &'a [f32],
    pub pose_detections: &'a [PoseDetection],
    pub hands_per_subject: &'a [Vec<HandTelemetry>],
}

/// Abstract inference engine implemented by CPU ORT, TensorRT shim, or mock backend.
pub trait InferenceBackend: Send {
    fn infer(&mut self, input: &InputTensor) -> Result<RawOutputs>;

    fn has_hand_model(&self) -> bool {
        false
    }

    fn infer_hand(&mut self, _crop: &HandCropTensor) -> Result<Option<HandRawOutput>> {
        Ok(None)
    }
}

/// Abstract preprocessing, mask synthesis/dilation, and wipe engine.
pub trait Postprocessor: Send {
    fn name(&self) -> &'static str;
    fn letterbox_preprocess(&mut self, frame: &RawFrame) -> InputTensor;
    fn anonymize_inplace(
        &mut self,
        frame: &mut RawFrame,
        detections: &FrameDetections<'_>,
        tensor: &InputTensor,
        cfg: &AnonymizeConfig,
    ) -> Result<usize>;
}

/// Reference portable scalar implementation of preprocessing and masking.
#[derive(Debug, Default)]
pub struct CpuScalarPostprocessor;

impl Postprocessor for CpuScalarPostprocessor {
    fn name(&self) -> &'static str {
        "cpu-scalar"
    }

    fn letterbox_preprocess(&mut self, frame: &RawFrame) -> InputTensor {
        letterbox_preprocess(frame)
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
        let pixels = (frame.width as usize).saturating_mul(frame.height as usize);
        let mut final_mask = if cfg.mask_mode == MaskMode::Face {
            let mut m = vec![0u8; pixels];
            shape_mask_for_mode(&mut m, tensor, detections, cfg);
            m
        } else {
            let mut raw_mask = synthesize_person_mask(
                detections.seg_candidates,
                detections.seg_protos,
                tensor,
                cfg.mask_threshold,
            );
            apply_pose_bbox_fallback(&mut raw_mask, detections.pose_detections, tensor);
            let mut dilated =
                dilate_mask(&raw_mask, frame.width, frame.height, cfg.mask_dilation_px);
            shape_mask_for_mode(&mut dilated, tensor, detections, cfg);
            dilated
        };

        let count = final_mask.iter().filter(|&&v| v != 0).count();
        apply_mask_inplace(frame, &final_mask);
        final_mask.zeroize();
        Ok(count)
    }
}

pub fn create_postprocessor(
    kind: PostprocKind,
    max_width: u32,
    max_height: u32,
) -> Result<Box<dyn Postprocessor>> {
    match kind {
        // Reserve GPU compute for AI models by default when `auto` is selected.
        PostprocKind::Auto | PostprocKind::CpuSimd => {
            let _ = (max_width, max_height);
            Ok(Box::new(crate::postproc_simd::CpuSimdPostprocessor::new()))
        }
        PostprocKind::CpuScalar => {
            let _ = (max_width, max_height);
            Ok(Box::new(CpuScalarPostprocessor))
        }
        PostprocKind::Cuda => {
            #[cfg(feature = "tensorrt")]
            {
                Ok(Box::new(crate::postproc_cuda::CudaPostprocessor::new(
                    max_width,
                    max_height,
                )?))
            }
            #[cfg(not(feature = "tensorrt"))]
            {
                let _ = (max_width, max_height);
                anyhow::bail!("Binary compiled without tensorrt/CUDA support")
            }
        }
    }
}

pub(crate) fn letterbox_geometry(width: u32, height: u32) -> (f32, u32, u32, u32, u32) {
    let dst_w = MODEL_SIZE;
    let dst_h = MODEL_SIZE;
    let src_w = width.max(1);
    let src_h = height.max(1);

    let scale = (dst_w as f32 / src_w as f32).min(dst_h as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as u32).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as u32).clamp(1, dst_h);

    let pad_x = (dst_w - new_w) / 2;
    let pad_y = (dst_h - new_h) / 2;
    (scale, new_w, new_h, pad_x, pad_y)
}

/// Letterboxes RGB24 source frame into NCHW `[1, 3, 640, 640]` `[0.0, 1.0]` tensor.
pub fn letterbox_preprocess(frame: &RawFrame) -> InputTensor {
    let dst_w = MODEL_SIZE;
    let dst_h = MODEL_SIZE;
    let src_w = frame.width.max(1);
    let src_h = frame.height.max(1);
    let (scale, new_w, new_h, pad_x, pad_y) = letterbox_geometry(frame.width, frame.height);

    let plane_len = (dst_w * dst_h) as usize;
    let mut tensor = vec![LETTERBOX_PAD_VAL; 3 * plane_len];

    let src = frame.data.as_slice();
    let expected_src_len = (frame.width * frame.height * 3) as usize;
    if src.len() >= expected_src_len && frame.width > 0 && frame.height > 0 {
        let inv_255 = 1.0f32 / 255.0;
        let x_lut: Vec<usize> = (0..new_w)
            .map(|dx| {
                let sx = (((dx as f32 + 0.5) / scale) - 0.5)
                    .round()
                    .clamp(0.0, (src_w - 1) as f32) as usize;
                sx * 3
            })
            .collect();

        for dy in 0..new_h {
            let sy = (((dy as f32 + 0.5) / scale) - 0.5)
                .round()
                .clamp(0.0, (src_h - 1) as f32) as usize;
            let out_row = (dy + pad_y) as usize * dst_w as usize + pad_x as usize;
            let src_row = sy * src_w as usize * 3;

            let (r_plane, rest) = tensor.split_at_mut(plane_len);
            let (g_plane, b_plane) = rest.split_at_mut(plane_len);
            let r_dst = &mut r_plane[out_row..out_row + new_w as usize];
            let g_dst = &mut g_plane[out_row..out_row + new_w as usize];
            let b_dst = &mut b_plane[out_row..out_row + new_w as usize];
            let src_slice = &src[src_row..src_row + src_w as usize * 3];

            for (dx, &sx3) in x_lut.iter().enumerate() {
                r_dst[dx] = src_slice[sx3] as f32 * inv_255;
                g_dst[dx] = src_slice[sx3 + 1] as f32 * inv_255;
                b_dst[dx] = src_slice[sx3 + 2] as f32 * inv_255;
            }
        }
    }

    InputTensor {
        model_width: dst_w,
        model_height: dst_h,
        src_width: frame.width,
        src_height: frame.height,
        scale,
        pad_x,
        pad_y,
        data: Zeroizing::new(tensor),
    }
}

pub fn box_iou(a: &BBox, b: &BBox) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);

    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }

    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub fn nms_by_bbox<T, F>(items: Vec<T>, iou_threshold: f32, bbox_fn: F) -> Vec<T>
where
    F: Fn(&T) -> &BBox,
{
    let mut indexed: Vec<(usize, T)> = items.into_iter().enumerate().collect();
    indexed.sort_by(|(_, a), (_, b)| {
        bbox_fn(b)
            .confidence
            .total_cmp(&bbox_fn(a).confidence)
    });

    let mut kept: Vec<T> = Vec::new();
    for (_, cand) in indexed {
        let cand_box = bbox_fn(&cand);
        let suppressed = kept
            .iter()
            .any(|k| box_iou(bbox_fn(k), cand_box) > iou_threshold);
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

/// Decodes YOLOv8n-seg head (`[1, 116, 8400]`) for person class (`0`) and applies NMS.
pub fn decode_seg_candidates(
    seg_boxes: &[f32],
    conf_threshold: f32,
    iou_threshold: f32,
) -> Vec<SegCandidate> {
    let expected_len = (4 + NUM_COCO_CLASSES + NUM_MASK_PROTOS) * NUM_ANCHORS;
    if seg_boxes.len() < expected_len {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    for a in 0..NUM_ANCHORS {
        let conf = seg_boxes[4 * NUM_ANCHORS + a];
        if conf < conf_threshold {
            continue;
        }
        let cx = seg_boxes[a];
        let cy = seg_boxes[NUM_ANCHORS + a];
        let w = seg_boxes[2 * NUM_ANCHORS + a];
        let h = seg_boxes[3 * NUM_ANCHORS + a];

        let mut coeffs = [0.0f32; NUM_MASK_PROTOS];
        for (c, slot) in coeffs.iter_mut().enumerate() {
            *slot = seg_boxes[(4 + NUM_COCO_CLASSES + c) * NUM_ANCHORS + a];
        }

        candidates.push(SegCandidate {
            bbox: BBox {
                x1: cx - w * 0.5,
                y1: cy - h * 0.5,
                x2: cx + w * 0.5,
                y2: cy + h * 0.5,
                confidence: conf,
            },
            coeffs,
        });
    }

    nms_by_bbox(candidates, iou_threshold, |c| &c.bbox)
}

/// Decodes YOLOv8n-pose head (`[1, 56, 8400]`) and applies NMS.
pub fn decode_pose_detections(
    pose_boxes: &[f32],
    conf_threshold: f32,
    iou_threshold: f32,
) -> Vec<PoseDetection> {
    let expected_len = (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS;
    if pose_boxes.len() < expected_len {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    for a in 0..NUM_ANCHORS {
        let conf = pose_boxes[4 * NUM_ANCHORS + a];
        if conf < conf_threshold {
            continue;
        }
        let cx = pose_boxes[a];
        let cy = pose_boxes[NUM_ANCHORS + a];
        let w = pose_boxes[2 * NUM_ANCHORS + a];
        let h = pose_boxes[3 * NUM_ANCHORS + a];

        let mut keypoints_model = [(0.0f32, 0.0f32, 0.0f32); NUM_KEYPOINTS];
        for (k, slot) in keypoints_model.iter_mut().enumerate() {
            let base = (5 + k * 3) * NUM_ANCHORS + a;
            *slot = (
                pose_boxes[base],
                pose_boxes[base + NUM_ANCHORS],
                pose_boxes[base + 2 * NUM_ANCHORS],
            );
        }

        candidates.push(PoseDetection {
            bbox: BBox {
                x1: cx - w * 0.5,
                y1: cy - h * 0.5,
                x2: cx + w * 0.5,
                y2: cy + h * 0.5,
                confidence: conf,
            },
            keypoints_model,
        });
    }

    let mut kept = nms_by_bbox(candidates, iou_threshold, |p| &p.bbox);
    // Ephemeral left-to-right per-frame ordering (zero cross-frame identity).
    kept.sort_by(|a, b| a.bbox.x1.total_cmp(&b.bbox.x1));
    kept
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn model_to_source_x(mx: f32, pad_x: u32, scale: f32, src_w: u32) -> f32 {
    ((mx - pad_x as f32) / scale).clamp(0.0, src_w as f32)
}

#[inline]
pub(crate) fn model_to_source_y(my: f32, pad_y: u32, scale: f32, src_h: u32) -> f32 {
    ((my - pad_y as f32) / scale).clamp(0.0, src_h as f32)
}

/// Synthesizes full-resolution binary foreground mask (0 or 1) from seg candidates and protos.
pub fn synthesize_person_mask(
    candidates: &[SegCandidate],
    seg_protos: &[f32],
    tensor: &InputTensor,
    mask_threshold: f32,
) -> Vec<u8> {
    let w = tensor.src_width as usize;
    let h = tensor.src_height as usize;
    let mut mask = vec![0u8; w * h];

    let proto_plane = PROTO_SIZE * PROTO_SIZE;
    if seg_protos.len() < NUM_MASK_PROTOS * proto_plane || w == 0 || h == 0 {
        return mask;
    }

    let proto_scale = PROTO_SIZE as f32 / MODEL_SIZE as f32;
    let mut proto_roi = vec![0.0f32; proto_plane];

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

        let px1 = ((cand.bbox.x1 * proto_scale).floor() as i32 - 1).clamp(0, (PROTO_SIZE - 1) as i32)
            as usize;
        let py1 = ((cand.bbox.y1 * proto_scale).floor() as i32 - 1).clamp(0, (PROTO_SIZE - 1) as i32)
            as usize;
        let px2 = ((cand.bbox.x2 * proto_scale).ceil() as i32 + 1).clamp(0, PROTO_SIZE as i32)
            as usize;
        let py2 = ((cand.bbox.y2 * proto_scale).ceil() as i32 + 1).clamp(0, PROTO_SIZE as i32)
            as usize;

        for py in py1..py2 {
            let row_off = py * PROTO_SIZE;
            for px in px1..px2 {
                let p_idx = row_off + px;
                let mut sum = 0.0f32;
                for (c, &coeff) in cand.coeffs.iter().enumerate() {
                    sum += coeff * seg_protos[c * proto_plane + p_idx];
                }
                proto_roi[p_idx] = sigmoid(sum);
            }
        }

        for sy in by1..by2 {
            let py_f = ((sy as f32 + 0.5) * tensor.scale + tensor.pad_y as f32) * proto_scale - 0.5;
            let py0 = py_f.floor().clamp(0.0, (PROTO_SIZE - 1) as f32) as usize;
            let py1_i = (py0 + 1).min(PROTO_SIZE - 1);
            let wy = (py_f - py0 as f32).clamp(0.0, 1.0);
            let row_m = sy * w;

            for sx in bx1..bx2 {
                let px_f =
                    ((sx as f32 + 0.5) * tensor.scale + tensor.pad_x as f32) * proto_scale - 0.5;
                let px0 = px_f.floor().clamp(0.0, (PROTO_SIZE - 1) as f32) as usize;
                let px1_i = (px0 + 1).min(PROTO_SIZE - 1);
                let wx = (px_f - px0 as f32).clamp(0.0, 1.0);

                let v00 = proto_roi[py0 * PROTO_SIZE + px0];
                let v10 = proto_roi[py0 * PROTO_SIZE + px1_i];
                let v01 = proto_roi[py1_i * PROTO_SIZE + px0];
                let v11 = proto_roi[py1_i * PROTO_SIZE + px1_i];

                let top = v00 + wx * (v10 - v00);
                let bot = v01 + wx * (v11 - v01);
                let prob = top + wy * (bot - top);

                if prob >= mask_threshold {
                    mask[row_m + sx] = 1;
                }
            }
        }
    }

    mask
}

/// O(W * H) separable square morphological dilation (`(2*radius+1) x (2*radius+1)`).
pub fn dilate_mask(mask: &[u8], width: u32, height: u32, radius: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if mask.len() < w * h || w == 0 || h == 0 || radius == 0 {
        return mask.to_vec();
    }

    let r = radius as usize;
    let mut horiz = vec![0u8; w * h];

    // Horizontal 1D dilation via sliding foreground count, skipping empty rows.
    for y in 0..h {
        let row = y * w;
        if !mask[row..row + w].iter().any(|&v| v != 0) {
            continue;
        }
        let mut count = 0usize;
        let init_end = r.min(w - 1);
        for x in 0..=init_end {
            if mask[row + x] != 0 {
                count += 1;
            }
        }
        for x in 0..w {
            if x > r && mask[row + x - r - 1] != 0 {
                count -= 1;
            }
            if x + r < w && x > 0 && mask[row + x + r] != 0 {
                count += 1;
            }
            if count > 0 {
                horiz[row + x] = 1;
            }
        }
    }

    // Row-major vertical 1D dilation over `horiz` for sequential cache access.
    let mut out = vec![0u8; w * h];
    let mut col_counts = vec![0usize; w];
    let init_end = r.min(h - 1);
    for y in 0..=init_end {
        let h_row = &horiz[y * w..(y + 1) * w];
        for (c, &v) in col_counts.iter_mut().zip(h_row) {
            if v != 0 {
                *c += 1;
            }
        }
    }
    for y in 0..h {
        if y > r {
            let sub_row = &horiz[(y - r - 1) * w..(y - r) * w];
            for (c, &v) in col_counts.iter_mut().zip(sub_row) {
                if v != 0 {
                    *c -= 1;
                }
            }
        }
        if y > 0 && y + r < h {
            let add_row = &horiz[(y + r) * w..(y + r + 1) * w];
            for (c, &v) in col_counts.iter_mut().zip(add_row) {
                if v != 0 {
                    *c += 1;
                }
            }
        }
        let out_row = &mut out[y * w..(y + 1) * w];
        for (dst, &c) in out_row.iter_mut().zip(&col_counts) {
            if c > 0 {
                *dst = 1;
            }
        }
    }

    out
}

/// Covers missed segmentation instances with the pose detection bounding box so no
/// detected subject can pass through unmasked (strict fail-closed anonymization).
pub fn apply_pose_bbox_fallback(mask: &mut [u8], poses: &[PoseDetection], tensor: &InputTensor) {
    let w = tensor.src_width as usize;
    let h = tensor.src_height as usize;
    if mask.len() < w * h || w == 0 || h == 0 {
        return;
    }

    for pose in poses {
        let bx1 = model_to_source_x(pose.bbox.x1, tensor.pad_x, tensor.scale, tensor.src_width)
            .floor() as usize;
        let by1 = model_to_source_y(pose.bbox.y1, tensor.pad_y, tensor.scale, tensor.src_height)
            .floor() as usize;
        let bx2 = model_to_source_x(pose.bbox.x2, tensor.pad_x, tensor.scale, tensor.src_width)
            .ceil() as usize;
        let by2 = model_to_source_y(pose.bbox.y2, tensor.pad_y, tensor.scale, tensor.src_height)
            .ceil() as usize;

        let bx2 = bx2.min(w);
        let by2 = by2.min(h);
        if bx1 >= bx2 || by1 >= by2 {
            continue;
        }

        let area = (bx2 - bx1) * (by2 - by1);
        let mut covered = 0usize;
        for sy in by1..by2 {
            let row = &mask[sy * w + bx1..sy * w + bx2];
            covered += row.iter().filter(|&&v| v != 0).count();
        }

        if covered * 10 < area {
            for sy in by1..by2 {
                mask[sy * w + bx1..sy * w + bx2].fill(1);
            }
        }
    }
}

/// Overwrites every foreground pixel in-place in volatile RAM with `(128, 128, 128)`.
pub fn apply_mask_inplace(frame: &mut RawFrame, dilated_mask: &[u8]) {
    let pixels = (frame.width * frame.height) as usize;
    let buf = frame.data.as_mut_slice();
    if buf.len() < pixels * 3 || dilated_mask.len() < pixels {
        return;
    }

    for (idx, &fg) in dilated_mask.iter().take(pixels).enumerate() {
        if fg != 0 {
            let base = idx * 3;
            buf[base] = ANON_RGB[0];
            buf[base + 1] = ANON_RGB[1];
            buf[base + 2] = ANON_RGB[2];
        }
    }
}

/// Builds up to `MAX_HAND_CROPS_PER_FRAME` rotated square hand crop specifications
/// from detected pose wrists (`9`, `10`) and elbows (`7`, `8`).
pub fn build_hand_crop_specs(poses: &[PoseDetection], tensor: &InputTensor) -> Vec<HandCropSpec> {
    let mut specs = Vec::new();
    let min_dim = tensor.src_width.min(tensor.src_height).max(1) as f32;
    let max_crop = (min_dim * 0.75).max(144.0);

    for (subject_index, pose) in poses.iter().enumerate() {
        let bx1 = model_to_source_x(pose.bbox.x1, tensor.pad_x, tensor.scale, tensor.src_width);
        let bx2 = model_to_source_x(pose.bbox.x2, tensor.pad_x, tensor.scale, tensor.src_width);
        let bbox_w = (bx2 - bx1).max(1.0);

        for (side, elbow_idx, wrist_idx) in [(HandSide::Left, 7usize, 9usize), (HandSide::Right, 8usize, 10usize)] {
            if specs.len() >= MAX_HAND_CROPS_PER_FRAME {
                return specs;
            }
            let (wx_m, wy_m, w_conf) = pose.keypoints_model[wrist_idx];
            if w_conf < 0.25 {
                continue;
            }
            let wx = model_to_source_x(wx_m, tensor.pad_x, tensor.scale, tensor.src_width);
            let wy = model_to_source_y(wy_m, tensor.pad_y, tensor.scale, tensor.src_height);

            let (ex_m, ey_m, e_conf) = pose.keypoints_model[elbow_idx];
            let (palm_cx, palm_cy, crop_size, right_x, right_y, down_x, down_y) = if e_conf >= 0.25 {
                let ex = model_to_source_x(ex_m, tensor.pad_x, tensor.scale, tensor.src_width);
                let ey = model_to_source_y(ey_m, tensor.pad_y, tensor.scale, tensor.src_height);
                let dx = wx - ex;
                let dy = wy - ey;
                let forearm_len = dx.hypot(dy);
                if forearm_len >= 8.0 {
                    let ux = dx / forearm_len;
                    let uy = dy / forearm_len;
                    let cx = wx + 0.38 * forearm_len * ux;
                    let cy = wy + 0.38 * forearm_len * uy;
                    let size = (forearm_len * 1.9).clamp(144.0, max_crop);
                    (cx, cy, size, -uy, ux, -ux, -uy)
                } else {
                    let size = (bbox_w * 0.65).clamp(160.0, 420.0);
                    (wx, wy, size, 1.0, 0.0, 0.0, 1.0)
                }
            } else {
                let size = (bbox_w * 0.65).clamp(160.0, 420.0);
                (wx, wy, size, 1.0, 0.0, 0.0, 1.0)
            };

            specs.push(HandCropSpec {
                subject_index,
                side,
                palm_cx,
                palm_cy,
                crop_size,
                right_x,
                right_y,
                down_x,
                down_y,
            });
        }
    }

    specs
}

/// Samples a `224x224` NHWC RGB `[0.0, 1.0]` hand crop directly from volatile `RawFrame`.
pub fn extract_hand_crop(frame: &RawFrame, spec: &HandCropSpec) -> HandCropTensor {
    let size = HAND_MODEL_SIZE as usize;
    let mut data = vec![0.0f32; size * size * 3];
    let w = frame.width as usize;
    let h = frame.height as usize;
    let src = frame.data.as_slice();
    if w == 0 || h == 0 || src.len() < w * h * 3 {
        return HandCropTensor {
            data: Zeroizing::new(data),
        };
    }

    let inv_size = 1.0 / HAND_MODEL_SIZE as f32;
    let inv_255 = 1.0 / 255.0;
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    for cy in 0..size {
        let ny = ((cy as f32 + 0.5) * inv_size - 0.5) * spec.crop_size;
        let row_cx = spec.palm_cx + ny * spec.down_x;
        let row_cy = spec.palm_cy + ny * spec.down_y;

        for cx in 0..size {
            let nx = ((cx as f32 + 0.5) * inv_size - 0.5) * spec.crop_size;
            let sx = row_cx + nx * spec.right_x;
            let sy = row_cy + nx * spec.right_y;

            let dst_idx = (cy * size + cx) * 3;
            if sx < 0.0 || sy < 0.0 || sx > max_x as f32 || sy > max_y as f32 {
                continue;
            }

            let x0 = (sx.floor() as isize).clamp(0, max_x) as usize;
            let y0 = (sy.floor() as isize).clamp(0, max_y) as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let wx = (sx - x0 as f32).clamp(0.0, 1.0);
            let wy = (sy - y0 as f32).clamp(0.0, 1.0);

            let i00 = (y0 * w + x0) * 3;
            let i10 = (y0 * w + x1) * 3;
            let i01 = (y1 * w + x0) * 3;
            let i11 = (y1 * w + x1) * 3;

            for c in 0..3 {
                let top = src[i00 + c] as f32 + wx * (src[i10 + c] as f32 - src[i00 + c] as f32);
                let bot = src[i01 + c] as f32 + wx * (src[i11 + c] as f32 - src[i01 + c] as f32);
                data[dst_idx + c] = (top + wy * (bot - top)) * inv_255;
            }
        }
    }

    HandCropTensor {
        data: Zeroizing::new(data),
    }
}

/// Maps 21 `[0, 224]` hand landmarks back into normalized `[0.0, 1.0]` frame coordinates.
pub fn map_hand_landmarks(
    spec: &HandCropSpec,
    raw: &HandRawOutput,
    src_w: u32,
    src_h: u32,
) -> HandTelemetry {
    let w_f = src_w.max(1) as f32;
    let h_f = src_h.max(1) as f32;
    let inv_size = 1.0 / HAND_MODEL_SIZE as f32;
    let conf = raw.presence.clamp(0.0, 1.0);

    let landmarks = raw
        .landmarks
        .iter()
        .enumerate()
        .map(|(k, &(lx, ly, _lz))| {
            let nx = (lx * inv_size - 0.5) * spec.crop_size;
            let ny = (ly * inv_size - 0.5) * spec.crop_size;
            let sx = spec.palm_cx + nx * spec.right_x + ny * spec.down_x;
            let sy = spec.palm_cy + nx * spec.right_y + ny * spec.down_y;
            Keypoint {
                name: HAND_LANDMARK_NAMES[k],
                x: (sx / w_f).clamp(0.0, 1.0),
                y: (sy / h_f).clamp(0.0, 1.0),
                confidence: conf,
            }
        })
        .collect();

    HandTelemetry {
        side: spec.side,
        confidence: conf,
        landmarks,
    }
}

#[derive(Debug, Clone, Copy)]
struct FaceEllipse {
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
}

fn pose_kp_src(pose: &PoseDetection, idx: usize, tensor: &InputTensor) -> Option<(f32, f32)> {
    let (mx, my, conf) = pose.keypoints_model[idx];
    if conf < 0.25 {
        return None;
    }
    Some((
        model_to_source_x(mx, tensor.pad_x, tensor.scale, tensor.src_width),
        model_to_source_y(my, tensor.pad_y, tensor.scale, tensor.src_height),
    ))
}

fn bbox_to_source(bbox: &BBox, tensor: &InputTensor) -> (f32, f32, f32, f32, f32, f32) {
    let bx1 = model_to_source_x(bbox.x1, tensor.pad_x, tensor.scale, tensor.src_width);
    let by1 = model_to_source_y(bbox.y1, tensor.pad_y, tensor.scale, tensor.src_height);
    let bx2 = model_to_source_x(bbox.x2, tensor.pad_x, tensor.scale, tensor.src_width);
    let by2 = model_to_source_y(bbox.y2, tensor.pad_y, tensor.scale, tensor.src_height);
    let bw = (bx2 - bx1).max(1.0);
    let bh = (by2 - by1).max(1.0);
    (bx1, by1, bx2, by2, bw, bh)
}

fn head_fallback_ellipse(bbox: &BBox, tensor: &InputTensor, dil: f32) -> FaceEllipse {
    let (bx1, by1, bx2, _by2, bw, bh) = bbox_to_source(bbox, tensor);
    FaceEllipse {
        cx: (bx1 + bx2) * 0.5,
        cy: by1 + bh * 0.14,
        rx: bw * 0.26 + dil,
        ry: bh * 0.16 + dil,
    }
}

fn compute_face_ellipse(
    pose: &PoseDetection,
    tensor: &InputTensor,
    dilation_px: u32,
) -> FaceEllipse {
    let (_bx1, _by1, _bx2, _by2, bw, bh) = bbox_to_source(&pose.bbox, tensor);
    let dil = dilation_px as f32;

    let mut head_pts = Vec::with_capacity(5);
    for k in 0..5 {
        if let Some(pt) = pose_kp_src(pose, k, tensor) {
            head_pts.push(pt);
        }
    }

    if head_pts.is_empty() {
        return head_fallback_ellipse(&pose.bbox, tensor, dil);
    }

    let cx = head_pts.iter().map(|p| p.0).sum::<f32>() / head_pts.len() as f32;
    let cy = head_pts.iter().map(|p| p.1).sum::<f32>() / head_pts.len() as f32;
    let max_dist = head_pts
        .iter()
        .map(|&(x, y)| (x - cx).hypot(y - cy))
        .fold(0.0f32, f32::max);

    let mut r = (max_dist * 1.85).max(bw * 0.22);
    if let (Some(le), Some(re)) = (pose_kp_src(pose, 3, tensor), pose_kp_src(pose, 4, tensor)) {
        r = r.max((le.0 - re.0).hypot(le.1 - re.1) * 0.85);
    }
    if let (Some(le), Some(re)) = (pose_kp_src(pose, 1, tensor), pose_kp_src(pose, 2, tensor)) {
        r = r.max((le.0 - re.0).hypot(le.1 - re.1) * 2.1);
    }
    if let (Some(ls), Some(rs)) = (pose_kp_src(pose, 5, tensor), pose_kp_src(pose, 6, tensor)) {
        r = r.max((ls.0 - rs.0).hypot(ls.1 - rs.1) * 0.36);
    }

    let max_r = (bw.max(bh) * 0.45).max(18.0);
    let radius = r.clamp(14.0, max_r);
    FaceEllipse {
        cx,
        cy,
        rx: radius + dil,
        ry: radius * 1.25 + dil,
    }
}

fn paint_ellipse(mask: &mut [u8], w: usize, h: usize, e: FaceEllipse, val: u8) {
    if w == 0 || h == 0 || e.rx <= 0.0 || e.ry <= 0.0 || mask.len() < w * h {
        return;
    }
    let x0 = (e.cx - e.rx).floor().max(0.0) as usize;
    let y0 = (e.cy - e.ry).floor().max(0.0) as usize;
    let x1 = ((e.cx + e.rx).ceil() as usize + 1).min(w);
    let y1 = ((e.cy + e.ry).ceil() as usize + 1).min(h);
    let inv_rx2 = 1.0 / (e.rx * e.rx);
    let inv_ry2 = 1.0 / (e.ry * e.ry);

    for y in y0..y1 {
        let dy = y as f32 - e.cy;
        let dy_term = dy * dy * inv_ry2;
        if dy_term > 1.0 {
            continue;
        }
        let row = &mut mask[y * w..(y + 1) * w];
        for (x, cell) in row[x0..x1].iter_mut().enumerate() {
            let dx = (x + x0) as f32 - e.cx;
            if dx * dx * inv_rx2 + dy_term <= 1.0 {
                *cell = val;
            }
        }
    }
}

fn paint_capsule(
    mask: &mut [u8],
    w: usize,
    h: usize,
    p0: (f32, f32),
    p1: (f32, f32),
    radius: f32,
    val: u8,
) {
    if w == 0 || h == 0 || radius <= 0.0 || mask.len() < w * h {
        return;
    }
    let x0 = (p0.0.min(p1.0) - radius).floor().max(0.0) as usize;
    let y0 = (p0.1.min(p1.1) - radius).floor().max(0.0) as usize;
    let x1 = ((p0.0.max(p1.0) + radius).ceil() as usize + 1).min(w);
    let y1 = ((p0.1.max(p1.1) + radius).ceil() as usize + 1).min(h);
    let r2 = radius * radius;
    let vx = p1.0 - p0.0;
    let vy = p1.1 - p0.1;
    let len2 = vx * vx + vy * vy;

    for y in y0..y1 {
        let py = y as f32;
        let row = &mut mask[y * w..(y + 1) * w];
        for (off, cell) in row[x0..x1].iter_mut().enumerate() {
            let px = (x0 + off) as f32;
            let t = if len2 > 1e-6 {
                (((px - p0.0) * vx + (py - p0.1) * vy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = px - (p0.0 + t * vx);
            let dy = py - (p0.1 + t * vy);
            if dx * dx + dy * dy <= r2 {
                *cell = val;
            }
        }
    }
}

fn paint_fail_closed_faces(
    mask: &mut [u8],
    w: usize,
    h: usize,
    tensor: &InputTensor,
    detections: &FrameDetections<'_>,
    dilation_px: u32,
) {
    let dil = dilation_px as f32;
    for pose in detections.pose_detections {
        let face = compute_face_ellipse(pose, tensor, dilation_px);
        paint_ellipse(mask, w, h, face, 1);
    }
    for seg in detections.seg_candidates {
        let has_matching_pose = detections
            .pose_detections
            .iter()
            .any(|pose| box_iou(&seg.bbox, &pose.bbox) >= 0.25);
        if !has_matching_pose {
            paint_ellipse(mask, w, h, head_fallback_ellipse(&seg.bbox, tensor, dil), 1);
        }
    }
}

/// Shapes a full-resolution binary mask according to `cfg.mask_mode`.
pub fn shape_mask_for_mode(
    mask: &mut [u8],
    tensor: &InputTensor,
    detections: &FrameDetections<'_>,
    cfg: &AnonymizeConfig,
) {
    let w = tensor.src_width as usize;
    let h = tensor.src_height as usize;
    if w == 0 || h == 0 || mask.len() < w * h {
        return;
    }
    let dil = cfg.mask_dilation_px as f32;

    match cfg.mask_mode {
        MaskMode::All => {}
        MaskMode::Face => {
            mask[..w * h].fill(0);
            paint_fail_closed_faces(mask, w, h, tensor, detections, cfg.mask_dilation_px);
        }
        MaskMode::Body => {
            for (subj_idx, pose) in detections.pose_detections.iter().enumerate() {
                let (_bx1, _by1, _bx2, _by2, bw, bh) = bbox_to_source(&pose.bbox, tensor);
                let max_r = (bw.max(bh) * 0.16).max(18.0);

                let forearm_len = [(7usize, 9usize), (8usize, 10usize)]
                    .into_iter()
                    .filter_map(|(ei, wi)| {
                        let e = pose_kp_src(pose, ei, tensor)?;
                        let wr = pose_kp_src(pose, wi, tensor)?;
                        Some((wr.0 - e.0).hypot(wr.1 - e.1))
                    })
                    .filter(|&len| len >= 8.0)
                    .fold(0.0f32, f32::max);

                let base_r = if forearm_len > 0.0 {
                    forearm_len * 0.28
                } else if let (Some(ls), Some(rs)) =
                    (pose_kp_src(pose, 5, tensor), pose_kp_src(pose, 6, tensor))
                {
                    (ls.0 - rs.0).hypot(ls.1 - rs.1) * 0.22
                } else {
                    bw * 0.10
                };
                let arm_r = base_r.clamp(14.0, max_r) + dil * 0.75;

                for (si, ei, wi) in [(5usize, 7usize, 9usize), (6usize, 8usize, 10usize)] {
                    let sh = pose_kp_src(pose, si, tensor);
                    let el = pose_kp_src(pose, ei, tensor);
                    let wr = pose_kp_src(pose, wi, tensor);

                    if let (Some(s), Some(e)) = (sh, el) {
                        let start = (s.0 + 0.28 * (e.0 - s.0), s.1 + 0.28 * (e.1 - s.1));
                        paint_capsule(mask, w, h, start, e, arm_r, 0);
                    }
                    if let (Some(e), Some(wr_pt)) = (el, wr) {
                        paint_capsule(mask, w, h, e, wr_pt, arm_r, 0);
                        let hand_end = (
                            wr_pt.0 + 0.55 * (wr_pt.0 - e.0),
                            wr_pt.1 + 0.55 * (wr_pt.1 - e.1),
                        );
                        paint_capsule(mask, w, h, wr_pt, hand_end, arm_r * 1.45, 0);
                    } else if let Some(wr_pt) = wr {
                        paint_capsule(mask, w, h, wr_pt, wr_pt, arm_r * 1.5, 0);
                    }
                }

                if let Some(hands) = detections.hands_per_subject.get(subj_idx) {
                    let w_f = tensor.src_width as f32;
                    let h_f = tensor.src_height as f32;
                    for hand in hands {
                        if hand.landmarks.is_empty() {
                            continue;
                        }
                        let mut min_x = f32::INFINITY;
                        let mut min_y = f32::INFINITY;
                        let mut max_x = f32::NEG_INFINITY;
                        let mut max_y = f32::NEG_INFINITY;
                        for lm in &hand.landmarks {
                            let sx = lm.x * w_f;
                            let sy = lm.y * h_f;
                            min_x = min_x.min(sx);
                            min_y = min_y.min(sy);
                            max_x = max_x.max(sx);
                            max_y = max_y.max(sy);
                        }
                        let hx = (min_x + max_x) * 0.5;
                        let hy = (min_y + max_y) * 0.5;
                        let hr = (max_x - min_x).hypot(max_y - min_y) * 0.55 + dil + 10.0;
                        paint_capsule(mask, w, h, (hx, hy), (hx, hy), hr.max(20.0), 0);
                    }
                }
            }

            // Fail-closed face protection: arms/hands passing in front of a face never unmask it.
            paint_fail_closed_faces(mask, w, h, tensor, detections, cfg.mask_dilation_px);
        }
    }
}

/// Extracts normalized `[0.0, 1.0]` COCO-17 keypoints and 21-point hands with ephemeral `subject_index: 0..N`.
pub fn build_telemetry(
    frame_id: u64,
    timestamp_ns: u64,
    poses: &[PoseDetection],
    hands_per_subject: &[Vec<HandTelemetry>],
    tensor: &InputTensor,
) -> TelemetryFrame {
    let w_f = tensor.src_width.max(1) as f32;
    let h_f = tensor.src_height.max(1) as f32;

    let subjects: Vec<SubjectTelemetry> = poses
        .iter()
        .enumerate()
        .map(|(subject_index, pose)| {
            let full_body: Vec<Keypoint> = pose
                .keypoints_model
                .iter()
                .enumerate()
                .map(|(k, &(mx, my, conf))| {
                    let sx = model_to_source_x(mx, tensor.pad_x, tensor.scale, tensor.src_width);
                    let sy = model_to_source_y(my, tensor.pad_y, tensor.scale, tensor.src_height);
                    Keypoint {
                        name: COCO_KEYPOINT_NAMES[k],
                        x: (sx / w_f).clamp(0.0, 1.0),
                        y: (sy / h_f).clamp(0.0, 1.0),
                        confidence: conf.clamp(0.0, 1.0),
                    }
                })
                .collect();
            let upper_body = full_body[..UPPER_BODY_KEYPOINTS].to_vec();
            let hands = hands_per_subject
                .get(subject_index)
                .cloned()
                .unwrap_or_default();
            SubjectTelemetry {
                subject_index,
                upper_body,
                full_body,
                hands,
            }
        })
        .collect();

    TelemetryFrame {
        frame_id,
        timestamp_ns,
        infer_ms: 0,
        postproc_ms: 0,
        total_ms: 0,
        masked_pixels: 0,
        mask_mode: MaskMode::All,
        subject_count: subjects.len(),
        subjects,
    }
}

fn draw_pixel(buf: &mut [u8], width: u32, height: u32, x: i32, y: i32, rgb: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as u32) < width && (y as u32) < height {
        let idx = ((y as u32 * width + x as u32) * 3) as usize;
        if idx + 2 < buf.len() {
            buf[idx] = rgb[0];
            buf[idx + 1] = rgb[1];
            buf[idx + 2] = rgb[2];
        }
    }
}

fn draw_circle(buf: &mut [u8], width: u32, height: u32, cx: i32, cy: i32, r: i32, rgb: [u8; 3]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                draw_pixel(buf, width, height, cx + dx, cy + dy, rgb);
            }
        }
    }
}

fn draw_line(
    buf: &mut [u8],
    width: u32,
    height: u32,
    p0: (i32, i32),
    p1: (i32, i32),
    rgb: [u8; 3],
) {
    let (mut x, mut y) = p0;
    let (x1, y1) = p1;
    let dx = (x1 - x).abs();
    let dy = -(y1 - y).abs();
    let sx = if x < x1 { 1 } else { -1 };
    let sy = if y < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        draw_circle(buf, width, height, x, y, 1, rgb);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Draws COCO-17 body and 21-point hand skeletons onto an already-anonymized RGB24 buffer.
pub fn draw_skeleton_overlay(
    buf: &mut [u8],
    width: u32,
    height: u32,
    telemetry: &TelemetryFrame,
    kp_conf_threshold: f32,
) {
    let w_f = width as f32;
    let h_f = height as f32;
    let limb_rgb = [0, 220, 120];
    let joint_rgb = [255, 200, 40];
    let hand_bone_rgb = [34, 211, 238];
    let hand_joint_rgb = [244, 114, 182];

    for subj in &telemetry.subjects {
        if subj.full_body.len() >= NUM_KEYPOINTS {
            for &(a, b) in &COCO_SKELETON_EDGES {
                let ka = &subj.full_body[a];
                let kb = &subj.full_body[b];
                if ka.confidence >= kp_conf_threshold && kb.confidence >= kp_conf_threshold {
                    let x0 = (ka.x * w_f).round() as i32;
                    let y0 = (ka.y * h_f).round() as i32;
                    let x1 = (kb.x * w_f).round() as i32;
                    let y1 = (kb.y * h_f).round() as i32;
                    draw_line(buf, width, height, (x0, y0), (x1, y1), limb_rgb);
                }
            }
            for kp in &subj.full_body {
                if kp.confidence >= kp_conf_threshold {
                    let x = (kp.x * w_f).round() as i32;
                    let y = (kp.y * h_f).round() as i32;
                    draw_circle(buf, width, height, x, y, 3, joint_rgb);
                }
            }
        }

        for hand in &subj.hands {
            if hand.landmarks.len() < NUM_HAND_LANDMARKS {
                continue;
            }
            for &(a, b) in &HAND_SKELETON_EDGES {
                let ka = &hand.landmarks[a];
                let kb = &hand.landmarks[b];
                let x0 = (ka.x * w_f).round() as i32;
                let y0 = (ka.y * h_f).round() as i32;
                let x1 = (kb.x * w_f).round() as i32;
                let y1 = (kb.y * h_f).round() as i32;
                draw_line(buf, width, height, (x0, y0), (x1, y1), hand_bone_rgb);
            }
            for kp in &hand.landmarks {
                let x = (kp.x * w_f).round() as i32;
                let y = (kp.y * h_f).round() as i32;
                draw_circle(buf, width, height, x, y, 2, hand_joint_rgb);
            }
        }
    }
}

fn max_row_confidence(tensor: &[f32], row: usize) -> f32 {
    let start = row * NUM_ANCHORS;
    let end = start + NUM_ANCHORS;
    if tensor.len() < end {
        return 0.0;
    }
    tensor[start..end].iter().copied().fold(0.0f32, f32::max)
}

/// Processes a single frame strictly fail-closed using a caller-owned postprocessor.
pub fn process_frame_with(
    mut raw: RawFrame,
    backend: &mut dyn InferenceBackend,
    postproc: &mut dyn Postprocessor,
    cfg: &AnonymizeConfig,
) -> Option<ProcessOutcome> {
    let total_started = Instant::now();
    let pre_started = Instant::now();
    let tensor = postproc.letterbox_preprocess(&raw);
    let pre_elapsed = pre_started.elapsed();

    let started = Instant::now();
    let infer_res = backend.infer(&tensor);
    let primary_infer_ms = started.elapsed().as_millis() as u64;

    let outputs = match infer_res {
        Ok(out) if primary_infer_ms <= cfg.max_inference_ms => out,
        Ok(_) => {
            tracing::warn!(
                frame_id = raw.frame_id,
                infer_ms = primary_infer_ms,
                budget_ms = cfg.max_inference_ms,
                "Fail-closed: inference exceeded latency budget, dropping raw frame"
            );
            drop(tensor);
            drop(raw);
            return None;
        }
        Err(err) => {
            tracing::warn!(
                frame_id = raw.frame_id,
                %err,
                "Fail-closed: inference error, dropping raw frame"
            );
            drop(tensor);
            drop(raw);
            return None;
        }
    };

    let seg_candidates =
        decode_seg_candidates(&outputs.seg_boxes, cfg.conf_threshold, cfg.iou_threshold);
    let pose_detections =
        decode_pose_detections(&outputs.pose_boxes, cfg.conf_threshold, cfg.iou_threshold);

    let mut hands_per_subject: Vec<Vec<HandTelemetry>> = vec![Vec::new(); pose_detections.len()];
    if cfg.enable_hands && backend.has_hand_model() && !pose_detections.is_empty() {
        let hand_specs = build_hand_crop_specs(&pose_detections, &tensor);
        for spec in hand_specs {
            if started.elapsed().as_millis() as u64 + 6 >= cfg.max_inference_ms {
                break;
            }
            let crop = extract_hand_crop(&raw, &spec);
            match backend.infer_hand(&crop) {
                Ok(Some(hand_raw)) if hand_raw.presence >= HAND_PRESENCE_THRESHOLD => {
                    tracing::debug!(
                        frame_id = raw.frame_id,
                        subject_index = spec.subject_index,
                        side = ?spec.side,
                        presence = hand_raw.presence,
                        "Detected 21-point hand landmarks"
                    );
                    if let Some(slot) = hands_per_subject.get_mut(spec.subject_index) {
                        slot.push(map_hand_landmarks(&spec, &hand_raw, raw.width, raw.height));
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        frame_id = raw.frame_id,
                        subject_index = spec.subject_index,
                        %err,
                        "Fail-closed: hand landmark inference error, dropping raw frame"
                    );
                    drop(crop);
                    drop(tensor);
                    drop(raw);
                    return None;
                }
            }
            drop(crop);
        }
    }
    let infer_ms = started.elapsed().as_millis() as u64;
    if infer_ms > cfg.max_inference_ms {
        tracing::warn!(
            frame_id = raw.frame_id,
            infer_ms,
            budget_ms = cfg.max_inference_ms,
            "Fail-closed: inference including hand landmarks exceeded latency budget, dropping raw frame"
        );
        drop(tensor);
        drop(raw);
        return None;
    }

    let post_started = Instant::now();
    let detections = FrameDetections {
        seg_candidates: &seg_candidates,
        seg_protos: &outputs.seg_protos,
        pose_detections: &pose_detections,
        hands_per_subject: &hands_per_subject,
    };

    let masked_pixels = match postproc.anonymize_inplace(&mut raw, &detections, &tensor, cfg) {
        Ok(count) => count,
        Err(err) => {
            tracing::warn!(
                frame_id = raw.frame_id,
                %err,
                "Fail-closed: postprocessor error, dropping raw frame"
            );
            drop(tensor);
            drop(raw);
            return None;
        }
    };
    let postproc_ms = (pre_elapsed + post_started.elapsed()).as_millis() as u64;

    if tracing::enabled!(tracing::Level::DEBUG) {
        let max_seg_conf = max_row_confidence(&outputs.seg_boxes, 4);
        let max_pose_conf = max_row_confidence(&outputs.pose_boxes, 4);
        tracing::debug!(
            frame_id = raw.frame_id,
            seg_candidates = seg_candidates.len(),
            pose_detections = pose_detections.len(),
            max_seg_conf,
            max_pose_conf,
            masked_pixels,
            mask_mode = cfg.mask_mode.as_str(),
            infer_ms,
            postproc_ms,
            postproc = postproc.name(),
            "Frame detection debug"
        );
    }
    let mut telemetry = build_telemetry(
        raw.frame_id,
        raw.timestamp_ns,
        &pose_detections,
        &hands_per_subject,
        &tensor,
    );
    telemetry.infer_ms = infer_ms;
    telemetry.postproc_ms = postproc_ms;
    telemetry.masked_pixels = masked_pixels;
    telemetry.mask_mode = cfg.mask_mode;

    let mut anonymized_buf = raw.data.as_slice().to_vec();
    let width = raw.width;
    let height = raw.height;
    let frame_id = raw.frame_id;
    let timestamp_ns = raw.timestamp_ns;

    // Guarantee raw buffer and f32 tensor are zeroed and dropped prior to encoding or MQTT emit.
    drop(tensor);
    drop(raw);

    draw_skeleton_overlay(&mut anonymized_buf, width, height, &telemetry, 0.25);
    let total_ms = total_started.elapsed().as_millis() as u64;
    telemetry.total_ms = total_ms;

    Some(ProcessOutcome {
        anonymized: AnonymizedFrame {
            width,
            height,
            frame_id,
            timestamp_ns,
            data: anonymized_buf,
        },
        telemetry,
        infer_ms,
        postproc_ms,
        postproc_mode: postproc.name(),
        total_ms,
        masked_pixels,
    })
}

/// Processes a single frame strictly fail-closed using the default SIMD postprocessor.
#[cfg(test)]
pub fn process_frame(
    raw: RawFrame,
    backend: &mut dyn InferenceBackend,
    cfg: &AnonymizeConfig,
) -> Option<ProcessOutcome> {
    let mut postproc = crate::postproc_simd::CpuSimdPostprocessor::new();
    process_frame_with(raw, backend, &mut postproc, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}

    struct SyntheticOutputBackend {
        sleep_ms: u64,
        fail: bool,
    }

    impl InferenceBackend for SyntheticOutputBackend {
        fn infer(&mut self, _input: &InputTensor) -> Result<RawOutputs> {
            if self.sleep_ms > 0 {
                thread::sleep(Duration::from_millis(self.sleep_ms));
            }
            if self.fail {
                anyhow::bail!("simulated inference failure");
            }

            let mut seg_boxes = vec![0.0f32; (4 + NUM_COCO_CLASSES + NUM_MASK_PROTOS) * NUM_ANCHORS];
            let mut seg_protos = vec![-10.0f32; NUM_MASK_PROTOS * PROTO_SIZE * PROTO_SIZE];
            let mut pose_boxes = vec![0.0f32; (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS];

            // Anchor 0: person centered at (320, 320), size 200x300 in 640x640 space.
            seg_boxes[0] = 320.0;
            seg_boxes[NUM_ANCHORS] = 320.0;
            seg_boxes[2 * NUM_ANCHORS] = 200.0;
            seg_boxes[3 * NUM_ANCHORS] = 300.0;
            seg_boxes[4 * NUM_ANCHORS] = 0.92;
            seg_boxes[(4 + NUM_COCO_CLASSES) * NUM_ANCHORS] = 1.0;

            // Proto channel 0 high inside [55..105, 43..117] (centered in 160x160).
            for py in 43..117 {
                for px in 55..105 {
                    seg_protos[py * PROTO_SIZE + px] = 10.0;
                }
            }

            // Pose anchor 0: same person with 17 keypoints.
            pose_boxes[0] = 320.0;
            pose_boxes[NUM_ANCHORS] = 320.0;
            pose_boxes[2 * NUM_ANCHORS] = 200.0;
            pose_boxes[3 * NUM_ANCHORS] = 300.0;
            pose_boxes[4 * NUM_ANCHORS] = 0.91;
            for k in 0..NUM_KEYPOINTS {
                let base = (5 + k * 3) * NUM_ANCHORS;
                pose_boxes[base] = 300.0 + (k as f32) * 2.0;
                pose_boxes[base + NUM_ANCHORS] = 220.0 + (k as f32) * 10.0;
                pose_boxes[base + 2 * NUM_ANCHORS] = 0.95;
            }

            Ok(RawOutputs {
                seg_boxes,
                seg_protos,
                pose_boxes,
            })
        }
    }

    #[test]
    fn zeroize_traits_and_explicit_wipe() {
        assert_zeroize_on_drop::<RawFrame>();
        assert_zeroize_on_drop::<InputTensor>();

        let mut frame = RawFrame::new(4, 4, 1, 100, vec![255u8; 4 * 4 * 3]);
        let mut tensor = letterbox_preprocess(&frame);

        frame.zeroize();
        tensor.zeroize();

        assert!(frame.data.iter().all(|&b| b == 0));
        assert!(tensor.data.iter().all(|&f| f == 0.0));
    }

    #[test]
    fn letterbox_preserves_aspect_ratio_and_maps_coordinates() {
        let mut rgb = vec![0u8; 1920 * 1080 * 3];
        // Paint pixel (960, 540) bright red.
        let center_idx = (540 * 1920 + 960) * 3;
        rgb[center_idx] = 255;

        let raw = RawFrame::new(1920, 1080, 1, 42, rgb);
        let tensor = letterbox_preprocess(&raw);

        assert!((tensor.scale - (640.0 / 1920.0)).abs() < 1e-6);
        assert_eq!(tensor.pad_x, 0);
        assert_eq!(tensor.pad_y, 140);

        // Top padding bar must be letterbox grey.
        assert!((tensor.data[0] - LETTERBOX_PAD_VAL).abs() < 1e-5);

        let sx = model_to_source_x(320.0, tensor.pad_x, tensor.scale, tensor.src_width);
        let sy = model_to_source_y(320.0, tensor.pad_y, tensor.scale, tensor.src_height);
        assert!((sx - 960.0).abs() < 2.0);
        assert!((sy - 540.0).abs() < 2.0);
    }

    #[test]
    fn dilate_mask_expands_by_radius_and_respects_bounds() {
        let w = 9;
        let h = 9;
        let mut mask = vec![0u8; (w * h) as usize];
        mask[4 * w as usize + 4] = 1; // single center pixel
        mask[0] = 1; // top-left corner boundary check

        let dilated = dilate_mask(&mask, w, h, 2);
        // Center pixel should expand to [2..=6] x [2..=6]
        assert_eq!(dilated[2 * w as usize + 2], 1);
        assert_eq!(dilated[6 * w as usize + 6], 1);
        assert_eq!(dilated[w as usize + 4], 0);
        assert_eq!(dilated[7 * w as usize + 4], 0);
        // Corner pixel should expand to [0..=2] x [0..=2]
        assert_eq!(dilated[2 * w as usize + 2], 1);
        assert_eq!(dilated[3], 0);
    }

    #[test]
    fn nms_suppresses_overlapping_detections_and_keeps_distinct() {
        let make_pose = |x1: f32, conf: f32| -> Vec<f32> {
            let mut v = vec![0.0f32; (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS];
            v[0] = x1 + 50.0;
            v[NUM_ANCHORS] = 200.0;
            v[2 * NUM_ANCHORS] = 100.0;
            v[3 * NUM_ANCHORS] = 200.0;
            v[4 * NUM_ANCHORS] = conf;
            v
        };

        let mut pose_boxes = make_pose(100.0, 0.9);
        // Overlapping duplicate on anchor 1 with lower confidence
        pose_boxes[1] = 155.0;
        pose_boxes[NUM_ANCHORS + 1] = 200.0;
        pose_boxes[2 * NUM_ANCHORS + 1] = 100.0;
        pose_boxes[3 * NUM_ANCHORS + 1] = 200.0;
        pose_boxes[4 * NUM_ANCHORS + 1] = 0.7;

        // Distinct person far to the right on anchor 2
        pose_boxes[2] = 450.0;
        pose_boxes[NUM_ANCHORS + 2] = 200.0;
        pose_boxes[2 * NUM_ANCHORS + 2] = 100.0;
        pose_boxes[3 * NUM_ANCHORS + 2] = 200.0;
        pose_boxes[4 * NUM_ANCHORS + 2] = 0.8;

        let kept = decode_pose_detections(&pose_boxes, 0.35, 0.45);
        assert_eq!(kept.len(), 2);
        assert!(kept[0].bbox.x1 < kept[1].bbox.x1);
    }

    #[test]
    fn segmentation_wipe_produces_zero_variance_inside_mask_and_preserves_background() {
        let w = 320u32;
        let h = 240u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        // Fill frame with a high-variance pattern
        for (i, byte) in rgb.iter_mut().enumerate() {
            *byte = ((i * 37) % 251) as u8;
        }
        let bg_sample_before = [rgb[0], rgb[1], rgb[2]];

        let raw = RawFrame::new(w, h, 7, 123_456, rgb);
        let mut backend = SyntheticOutputBackend {
            sleep_ms: 0,
            fail: false,
        };
        let cfg = AnonymizeConfig {
            mask_dilation_px: 4,
            max_inference_ms: 500,
            ..Default::default()
        };

        // Run only segmentation overwrite (without skeleton overlay) via helper check
        let tensor = letterbox_preprocess(&raw);
        let out = backend.infer(&tensor).unwrap();
        let seg = decode_seg_candidates(&out.seg_boxes, cfg.conf_threshold, cfg.iou_threshold);
        let mask = synthesize_person_mask(&seg, &out.seg_protos, &tensor, cfg.mask_threshold);
        let dilated = dilate_mask(&mask, w, h, cfg.mask_dilation_px);

        let mut raw_check = RawFrame::new(w, h, 7, 123_456, raw.data.as_slice().to_vec());
        apply_mask_inplace(&mut raw_check, &dilated);

        let mut masked_pixels = 0usize;
        for (idx, &fg) in dilated.iter().enumerate().take((w * h) as usize) {
            if fg != 0 {
                masked_pixels += 1;
                assert_eq!(
                    &raw_check.data[idx * 3..idx * 3 + 3],
                    &ANON_RGB,
                    "masked pixel must have zero variance from (128,128,128)"
                );
            }
        }
        assert!(masked_pixels > 1000);
        // Top-left corner outside human box must remain untouched
        assert_eq!(dilated[0], 0);
        assert_eq!(raw_check.data[0..3], bg_sample_before);

        // Also run full process_frame and verify normalized telemetry
        let outcome = process_frame(raw, &mut backend, &cfg).expect("frame processed");
        let telem = &outcome.telemetry;
        assert!(outcome.masked_pixels > 1000);
        assert_eq!(telem.frame_id, 7);
        assert_eq!(telem.timestamp_ns, 123_456);
        assert_eq!(telem.infer_ms, outcome.infer_ms);
        assert_eq!(telem.total_ms, outcome.total_ms);
        assert_eq!(telem.masked_pixels, outcome.masked_pixels);
        assert_eq!(telem.subject_count, 1);
        assert_eq!(telem.subjects[0].subject_index, 0);
        assert_eq!(telem.subjects[0].upper_body.len(), UPPER_BODY_KEYPOINTS);
        assert_eq!(telem.subjects[0].full_body.len(), NUM_KEYPOINTS);
        for kp in &telem.subjects[0].full_body {
            assert!((0.0..=1.0).contains(&kp.x));
            assert!((0.0..=1.0).contains(&kp.y));
        }
    }

    #[test]
    fn fail_closed_drops_frame_on_error_or_timeout() {
        let make_raw = || RawFrame::new(320, 240, 1, 99, vec![200u8; 320 * 240 * 3]);
        let cfg = AnonymizeConfig {
            max_inference_ms: 10,
            ..Default::default()
        };

        let mut err_backend = SyntheticOutputBackend {
            sleep_ms: 0,
            fail: true,
        };
        assert!(process_frame(make_raw(), &mut err_backend, &cfg).is_none());

        let mut slow_backend = SyntheticOutputBackend {
            sleep_ms: 25,
            fail: false,
        };
        assert!(process_frame(make_raw(), &mut slow_backend, &cfg).is_none());
    }

    #[test]
    fn dilate_mask_handles_edge_radii_and_multicell_patterns() {
        let w = 11u32;
        let h = 7u32;
        let mut mask = vec![0u8; (w * h) as usize];
        mask[0] = 1;
        mask[3 * w as usize + 5] = 1;
        mask[6 * w as usize + 10] = 1;

        assert_eq!(dilate_mask(&mask, w, h, 0), mask);

        let full = dilate_mask(&mask, w, h, 20);
        assert!(full.iter().all(|&v| v == 1));

        // Reference brute-force square dilation check for parity with row-major sliding pass.
        let r = 2usize;
        let dilated = dilate_mask(&mask, w, h, r as u32);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut expected = 0u8;
                let y0 = y.saturating_sub(r);
                let y1 = (y + r).min(h as usize - 1);
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(w as usize - 1);
                'outer: for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        if mask[yy * w as usize + xx] != 0 {
                            expected = 1;
                            break 'outer;
                        }
                    }
                }
                assert_eq!(
                    dilated[y * w as usize + x],
                    expected,
                    "mismatch at ({x}, {y})"
                );
            }
        }
    }

    struct PoseOnlyBackend;

    impl InferenceBackend for PoseOnlyBackend {
        fn infer(&mut self, _input: &InputTensor) -> Result<RawOutputs> {
            let seg_boxes = vec![0.0f32; (4 + NUM_COCO_CLASSES + NUM_MASK_PROTOS) * NUM_ANCHORS];
            let seg_protos = vec![-10.0f32; NUM_MASK_PROTOS * PROTO_SIZE * PROTO_SIZE];
            let mut pose_boxes = vec![0.0f32; (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS];

            pose_boxes[0] = 320.0;
            pose_boxes[NUM_ANCHORS] = 320.0;
            pose_boxes[2 * NUM_ANCHORS] = 160.0;
            pose_boxes[3 * NUM_ANCHORS] = 240.0;
            pose_boxes[4 * NUM_ANCHORS] = 0.90;
            for k in 0..NUM_KEYPOINTS {
                let base = (5 + k * 3) * NUM_ANCHORS;
                pose_boxes[base] = 320.0;
                pose_boxes[base + NUM_ANCHORS] = 320.0;
                pose_boxes[base + 2 * NUM_ANCHORS] = 0.90;
            }

            Ok(RawOutputs {
                seg_boxes,
                seg_protos,
                pose_boxes,
            })
        }
    }

    #[test]
    fn pose_bbox_fallback_masks_subject_when_seg_misses() {
        let w = 640u32;
        let h = 480u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for (i, b) in rgb.iter_mut().enumerate() {
            *b = ((i * 19 + 7) % 251) as u8;
        }
        let mut raw = RawFrame::new(w, h, 2, 200, rgb);
        let tensor = letterbox_preprocess(&raw);
        let mut backend = PoseOnlyBackend;
        let out = backend.infer(&tensor).unwrap();

        let pose_detections = decode_pose_detections(&out.pose_boxes, 0.35, 0.45);
        assert_eq!(pose_detections.len(), 1);

        let mut mask = vec![0u8; (w * h) as usize];
        apply_pose_bbox_fallback(&mut mask, &pose_detections, &tensor);
        apply_mask_inplace(&mut raw, &mask);

        // Pose box in 640x640 (pad_y = 80, scale = 1.0): x=[240..400], y=[200..440] -> src y=[120..360]
        let mut inside_count = 0usize;
        for sy in 120..360 {
            for sx in 240..400 {
                inside_count += 1;
                let idx = (sy * w as usize + sx) * 3;
                assert_eq!(&raw.data[idx..idx + 3], &ANON_RGB);
            }
        }
        assert!(inside_count > 10_000);

        // Also check full process_frame reports non-zero masked_pixels when seg misses
        let raw_full = RawFrame::new(w, h, 3, 300, vec![42u8; (w * h * 3) as usize]);
        let cfg = AnonymizeConfig {
            max_inference_ms: 500,
            ..Default::default()
        };
        let outcome = process_frame(raw_full, &mut backend, &cfg).expect("frame processed");
        assert!(outcome.masked_pixels >= inside_count);
        assert_eq!(outcome.telemetry.subject_count, 1);
    }

    #[test]
    fn pose_bbox_fallback_preserves_tight_seg_mask_when_seg_present() {
        let w = 640u32;
        let h = 480u32;
        let raw = RawFrame::new(w, h, 4, 400, vec![50u8; (w * h * 3) as usize]);
        let tensor = letterbox_preprocess(&raw);

        let poses = vec![PoseDetection {
            bbox: BBox {
                x1: 220.0,
                y1: 200.0,
                x2: 420.0,
                y2: 440.0,
                confidence: 0.9,
            },
            keypoints_model: [(320.0, 320.0, 0.9); NUM_KEYPOINTS],
        }];

        // Mark inner half of the bbox (>10% area) as already segmented
        let mut mask = vec![0u8; (w * h) as usize];
        for sy in 160..320 {
            for sx in 260..380 {
                mask[sy * w as usize + sx] = 1;
            }
        }

        apply_pose_bbox_fallback(&mut mask, &poses, &tensor);

        // Corner pixel inside pose bbox [220..420, 120..360] outside seg silhouette stays 0
        assert_eq!(mask[125 * w as usize + 225], 0);
        assert_eq!(mask[200 * w as usize + 300], 1);
    }

    struct EmptyBackend;

    impl InferenceBackend for EmptyBackend {
        fn infer(&mut self, _input: &InputTensor) -> Result<RawOutputs> {
            Ok(RawOutputs {
                seg_boxes: vec![0.0f32; (4 + NUM_COCO_CLASSES + NUM_MASK_PROTOS) * NUM_ANCHORS],
                seg_protos: vec![0.0f32; NUM_MASK_PROTOS * PROTO_SIZE * PROTO_SIZE],
                pose_boxes: vec![0.0f32; (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS],
            })
        }
    }

    #[test]
    fn empty_detections_fast_path_preserves_frame() {
        let w = 320u32;
        let h = 240u32;
        let rgb: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| ((i * 13 + 5) % 256) as u8)
            .collect();
        let expected_rgb = rgb.clone();

        let raw = RawFrame::new(w, h, 8, 800, rgb);
        let mut backend = EmptyBackend;
        let cfg = AnonymizeConfig {
            max_inference_ms: 500,
            ..Default::default()
        };

        let outcome = process_frame(raw, &mut backend, &cfg).expect("empty frame processed");
        assert_eq!(outcome.masked_pixels, 0);
        assert_eq!(outcome.telemetry.subject_count, 0);
        assert_eq!(outcome.anonymized.data, expected_rgb);
    }

    struct FailingPostprocessor;

    impl Postprocessor for FailingPostprocessor {
        fn name(&self) -> &'static str {
            "failing"
        }

        fn letterbox_preprocess(&mut self, frame: &RawFrame) -> InputTensor {
            letterbox_preprocess(frame)
        }

        fn anonymize_inplace(
            &mut self,
            _frame: &mut RawFrame,
            _detections: &FrameDetections<'_>,
            _tensor: &InputTensor,
            _cfg: &AnonymizeConfig,
        ) -> Result<usize> {
            anyhow::bail!("simulated postprocessor failure")
        }
    }

    fn build_high_coverage_outputs() -> RawOutputs {
        let mut seg_boxes = vec![0.0_f32; 116 * NUM_ANCHORS];
        // Large centered person covering ~50%+ of 1920x1080 active region in 640x640 letterbox.
        seg_boxes[0] = 320.0; // cx
        seg_boxes[NUM_ANCHORS] = 320.0; // cy
        seg_boxes[2 * NUM_ANCHORS] = 480.0; // w
        seg_boxes[3 * NUM_ANCHORS] = 360.0; // h
        seg_boxes[4 * NUM_ANCHORS] = 0.95; // person score (class 0)
        seg_boxes[84 * NUM_ANCHORS] = 10.0; // proto channel 0 coeff

        let mut seg_protos = vec![-10.0_f32; 32 * PROTO_SIZE * PROTO_SIZE];
        // Activate channel 0 across ~50%+ of the active frame area (x in 40..120, y in 35..125).
        for py in 35..125 {
            for px in 40..120 {
                seg_protos[py * PROTO_SIZE + px] = 10.0;
            }
        }

        let mut pose_boxes = vec![0.0_f32; 56 * NUM_ANCHORS];
        pose_boxes[0] = 320.0;
        pose_boxes[NUM_ANCHORS] = 320.0;
        pose_boxes[2 * NUM_ANCHORS] = 480.0;
        pose_boxes[3 * NUM_ANCHORS] = 360.0;
        pose_boxes[4 * NUM_ANCHORS] = 0.95;
        for kp in 0..NUM_KEYPOINTS {
            let base = (5 + kp * 3) * NUM_ANCHORS;
            pose_boxes[base] = 240.0 + (kp as f32) * 10.0;
            pose_boxes[base + NUM_ANCHORS] = 200.0 + (kp as f32) * 12.0;
            pose_boxes[base + 2 * NUM_ANCHORS] = 0.95;
        }

        RawOutputs {
            seg_boxes,
            seg_protos,
            pose_boxes,
        }
    }

    #[test]
    fn fail_closed_drops_frame_on_postprocessor_error() {
        let raw = RawFrame::new(320, 240, 10, 99, vec![200u8; 320 * 240 * 3]);
        let cfg = AnonymizeConfig {
            max_inference_ms: 500,
            ..Default::default()
        };
        let mut backend = SyntheticOutputBackend {
            sleep_ms: 0,
            fail: false,
        };
        let mut postproc = FailingPostprocessor;
        assert!(process_frame_with(raw, &mut backend, &mut postproc, &cfg).is_none());
    }

    #[test]
    fn simd_matches_scalar_reference_exact() {
        let mut scalar = CpuScalarPostprocessor;
        let mut simd = crate::postproc_simd::CpuSimdPostprocessor::new();
        let cfg = AnonymizeConfig::default();

        for &(w, h) in &[(640_u32, 480_u32), (645, 480), (1920, 1080)] {
            let pixels = (w * h) as usize;
            let rgb: Vec<u8> = (0..pixels * 3)
                .map(|i| ((i * 29 + 17) % 253) as u8)
                .collect();

            let raw_scalar = RawFrame::new(w, h, 1, 1000, rgb.clone());
            let raw_simd = RawFrame::new(w, h, 1, 1000, rgb.clone());
            let t_scalar = scalar.letterbox_preprocess(&raw_scalar);
            let t_simd = simd.letterbox_preprocess(&raw_simd);
            let max_diff = t_scalar
                .data
                .iter()
                .zip(t_simd.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "{w}x{h} letterbox max_diff={max_diff}");

            let out = SyntheticOutputBackend {
                sleep_ms: 0,
                fail: false,
            }
            .infer(&t_scalar)
            .unwrap();
            let seg = decode_seg_candidates(&out.seg_boxes, cfg.conf_threshold, cfg.iou_threshold);
            let poses =
                decode_pose_detections(&out.pose_boxes, cfg.conf_threshold, cfg.iou_threshold);

            let mut frame_scalar = raw_scalar;
            let mut frame_simd = raw_simd;
            let hands: Vec<Vec<HandTelemetry>> = Vec::new();
            let det_scalar = FrameDetections {
                seg_candidates: &seg,
                seg_protos: &out.seg_protos,
                pose_detections: &poses,
                hands_per_subject: &hands,
            };
            let px_scalar = scalar
                .anonymize_inplace(&mut frame_scalar, &det_scalar, &t_scalar, &cfg)
                .unwrap();
            let px_simd = simd
                .anonymize_inplace(&mut frame_simd, &det_scalar, &t_simd, &cfg)
                .unwrap();

            assert_eq!(px_simd, px_scalar, "{w}x{h} masked_pixels mismatch");
            assert_eq!(
                frame_simd.data.as_slice(),
                frame_scalar.data.as_slice(),
                "{w}x{h} anonymized RGB mismatch"
            );

            // Round-trip RGBA <-> RGB SIMD parity across padded stride
            let dst_stride = (w as usize) * 4 + 16;
            let mut rgba = vec![0_u8; dst_stride * h as usize];
            crate::postproc_simd::rgb_to_rgba_simd(&rgb, w, h, &mut rgba, dst_stride);
            assert_eq!(&rgba[0..4], &[rgb[0], rgb[1], rgb[2], 255]);
            let roundtrip = crate::postproc_simd::rgba_to_rgb_simd(&rgba, w, h, dst_stride);
            assert_eq!(roundtrip, rgb, "{w}x{h} RGBA<->RGB SIMD round-trip mismatch");
        }
    }

    #[cfg(feature = "tensorrt")]
    #[test]
    #[ignore = "Requires CUDA GPU device (/dev/nvmap) on Jetson hardware"]
    fn cuda_matches_scalar_reference() {
        let mut scalar = CpuScalarPostprocessor;
        let mut cuda = crate::postproc_cuda::CudaPostprocessor::new(1920, 1080)
            .expect("CUDA postprocessor initialized");
        let cfg = AnonymizeConfig::default();

        for &(w, h) in &[(640_u32, 480_u32), (1920, 1080)] {
            let pixels = (w * h) as usize;
            let rgb: Vec<u8> = (0..pixels * 3)
                .map(|i| ((i * 31 + 11) % 251) as u8)
                .collect();

            let raw_scalar = RawFrame::new(w, h, 2, 2000, rgb.clone());
            let raw_cuda = RawFrame::new(w, h, 2, 2000, rgb);
            let t_scalar = scalar.letterbox_preprocess(&raw_scalar);
            let t_cuda = cuda.letterbox_preprocess(&raw_cuda);
            let max_diff = t_scalar
                .data
                .iter()
                .zip(t_cuda.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "{w}x{h} CUDA letterbox max_diff={max_diff}");

            let out = SyntheticOutputBackend {
                sleep_ms: 0,
                fail: false,
            }
            .infer(&t_scalar)
            .unwrap();
            let seg = decode_seg_candidates(&out.seg_boxes, cfg.conf_threshold, cfg.iou_threshold);
            let poses =
                decode_pose_detections(&out.pose_boxes, cfg.conf_threshold, cfg.iou_threshold);

            let mut frame_scalar = raw_scalar;
            let mut frame_cuda = raw_cuda;
            let hands: Vec<Vec<HandTelemetry>> = Vec::new();
            let det_scalar = FrameDetections {
                seg_candidates: &seg,
                seg_protos: &out.seg_protos,
                pose_detections: &poses,
                hands_per_subject: &hands,
            };
            let px_scalar = scalar
                .anonymize_inplace(&mut frame_scalar, &det_scalar, &t_scalar, &cfg)
                .unwrap();
            let px_cuda = cuda
                .anonymize_inplace(&mut frame_cuda, &det_scalar, &t_cuda, &cfg)
                .unwrap();

            let px_diff = px_scalar.abs_diff(px_cuda);
            assert!(
                px_diff <= (w as usize + h as usize),
                "{w}x{h} CUDA masked_pixels diverged unexpectedly: scalar={px_scalar} cuda={px_cuda}"
            );

            let mut byte_diffs = 0usize;
            for p in 0..pixels {
                let s = &frame_scalar.data[p * 3..p * 3 + 3];
                let c = &frame_cuda.data[p * 3..p * 3 + 3];
                if s != c {
                    byte_diffs += 1;
                    // Differing boundary pixels must have one backend masked (128,128,128) and never corrupt background.
                    assert!(s == ANON_RGB || c == ANON_RGB, "non-boundary pixel mismatch at {p}");
                }
            }
            assert!(
                byte_diffs <= px_diff + (w as usize + h as usize),
                "{w}x{h} excessive pixel divergence: byte_diffs={byte_diffs}"
            );
        }
    }

    #[test]
    #[ignore = "throughput microbenchmark; run manually in --release with -- --ignored --nocapture"]
    fn bench_1080p_high_mask_coverage() {
        struct HighCoverageBackend {
            outputs: RawOutputs,
        }

        impl InferenceBackend for HighCoverageBackend {
            fn infer(&mut self, _input: &InputTensor) -> Result<RawOutputs> {
                Ok(self.outputs.clone())
            }
        }

        fn run_bench(
            label: &str,
            postproc: &mut dyn Postprocessor,
            backend: &mut HighCoverageBackend,
            cfg: &AnonymizeConfig,
        ) -> f64 {
            let mut samples = Vec::with_capacity(20);
            let mut last_masked_pixels = 0_usize;
            for iter in 0..21_u64 {
                let raw = RawFrame::new(
                    1920,
                    1080,
                    iter,
                    iter * 33_333_333,
                    vec![128_u8; 1920 * 1080 * 3],
                );
                let t0 = std::time::Instant::now();
                let outcome = process_frame_with(raw, backend, postproc, cfg)
                    .expect("1080p frame processed");
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(outcome.telemetry.subject_count, 1);
                assert!(
                    outcome.masked_pixels > 700_000,
                    "{label}: expected >700k masked pixels, got {}",
                    outcome.masked_pixels
                );
                last_masked_pixels = outcome.masked_pixels;
                if iter > 0 {
                    samples.push(elapsed_ms);
                }
            }
            let avg_ms = samples.iter().sum::<f64>() / (samples.len() as f64);
            let min_ms = samples.iter().copied().fold(f64::INFINITY, f64::min);
            let max_ms = samples.iter().copied().fold(0.0_f64, f64::max);
            println!(
                "bench_1080p[{label}]: avg_ms={avg_ms:.2} min_ms={min_ms:.2} max_ms={max_ms:.2} masked_pixels={last_masked_pixels}"
            );
            avg_ms
        }

        let mut backend = HighCoverageBackend {
            outputs: build_high_coverage_outputs(),
        };
        let cfg = AnonymizeConfig::default();

        let mut scalar = CpuScalarPostprocessor;
        let scalar_avg = run_bench("cpu-scalar", &mut scalar, &mut backend, &cfg);

        let mut simd = crate::postproc_simd::CpuSimdPostprocessor::new();
        let simd_avg = run_bench("cpu-simd", &mut simd, &mut backend, &cfg);
        println!(
            "bench_1080p speedup [cpu-simd vs cpu-scalar ({})]: {:.2}x",
            crate::postproc_simd::active_simd_isa(),
            scalar_avg / simd_avg.max(0.001)
        );

        #[cfg(feature = "tensorrt")]
        {
            let mut cuda = crate::postproc_cuda::CudaPostprocessor::new(1920, 1080)
                .expect("CUDA postprocessor initialized");
            let cuda_avg = run_bench("cuda", &mut cuda, &mut backend, &cfg);
            println!(
                "bench_1080p speedup [cuda vs cpu-scalar]: {:.2}x",
                scalar_avg / cuda_avg.max(0.001)
            );
        }
    }

    fn make_standing_pose() -> PoseDetection {
        let mut keypoints_model = [(0.0f32, 0.0f32, 0.0f32); NUM_KEYPOINTS];
        // Box roughly centered at x=[220..420], y=[140..500] in 640x480 (scale=1.0, pad_y=80)
        // Src coords: x=[220..420], y=[60..420]
        let src_kps = [
            (320.0, 95.0, 0.95),  // 0 nose
            (310.0, 88.0, 0.95),  // 1 left_eye
            (330.0, 88.0, 0.95),  // 2 right_eye
            (298.0, 95.0, 0.95),  // 3 left_ear
            (342.0, 95.0, 0.95),  // 4 right_ear
            (280.0, 155.0, 0.95), // 5 left_shoulder
            (360.0, 155.0, 0.95), // 6 right_shoulder
            (240.0, 215.0, 0.95), // 7 left_elbow
            (400.0, 215.0, 0.95), // 8 right_elbow
            (215.0, 275.0, 0.95), // 9 left_wrist
            (425.0, 275.0, 0.95), // 10 right_wrist
            (295.0, 280.0, 0.95), // 11 left_hip
            (345.0, 280.0, 0.95), // 12 right_hip
            (295.0, 345.0, 0.95), // 13 left_knee
            (345.0, 345.0, 0.95), // 14 right_knee
            (295.0, 410.0, 0.95), // 15 left_ankle
            (345.0, 410.0, 0.95), // 16 right_ankle
        ];
        for (i, &(sx, sy, conf)) in src_kps.iter().enumerate() {
            keypoints_model[i] = (sx, sy + 80.0, conf);
        }
        PoseDetection {
            bbox: BBox {
                x1: 200.0,
                y1: 140.0,
                x2: 440.0,
                y2: 500.0,
                confidence: 0.95,
            },
            keypoints_model,
        }
    }

    #[test]
    fn mask_mode_face_only_and_seg_fallback() {
        let w = 640u32;
        let h = 480u32;
        let raw = RawFrame::new(w, h, 1, 100, vec![20u8; (w * h * 3) as usize]);
        let tensor = letterbox_preprocess(&raw);
        let pose = make_standing_pose();
        let hands: Vec<Vec<HandTelemetry>> = vec![Vec::new()];
        let cfg = AnonymizeConfig {
            mask_mode: MaskMode::Face,
            mask_dilation_px: 4,
            ..Default::default()
        };

        let mut mask = vec![1u8; (w * h) as usize];
        let det = FrameDetections {
            seg_candidates: &[],
            seg_protos: &[],
            pose_detections: &[pose],
            hands_per_subject: &hands,
        };
        shape_mask_for_mode(&mut mask, &tensor, &det, &cfg);

        // Nose (320, 95) must be masked; torso (320, 220) and right wrist (425, 275) must be clear.
        assert_eq!(mask[95 * w as usize + 320], 1);
        assert_eq!(mask[220 * w as usize + 320], 0);
        assert_eq!(mask[275 * w as usize + 425], 0);

        // Seg-only fallback when pose is absent still masks top 28% head zone of seg bbox.
        let seg_only = SegCandidate {
            bbox: BBox {
                x1: 260.0,
                y1: 180.0, // src y=100
                x2: 380.0,
                y2: 480.0, // src y=400
                confidence: 0.9,
            },
            coeffs: [0.0; NUM_MASK_PROTOS],
        };
        let mut mask_seg = vec![0u8; (w * h) as usize];
        let det_seg = FrameDetections {
            seg_candidates: &[seg_only],
            seg_protos: &[],
            pose_detections: &[],
            hands_per_subject: &[],
        };
        shape_mask_for_mode(&mut mask_seg, &tensor, &det_seg, &cfg);
        assert_eq!(mask_seg[142 * w as usize + 320], 1);
        assert_eq!(mask_seg[300 * w as usize + 320], 0);
    }

    #[test]
    fn mask_mode_body_keeps_arms_free_and_protects_face() {
        let w = 640u32;
        let h = 480u32;
        let raw = RawFrame::new(w, h, 2, 200, vec![20u8; (w * h * 3) as usize]);
        let tensor = letterbox_preprocess(&raw);
        let mut pose = make_standing_pose();
        // Move right wrist right on top of the nose (320, 95) to verify face stays fail-closed masked!
        pose.keypoints_model[10] = (320.0, 95.0 + 80.0, 0.95);

        let hands: Vec<Vec<HandTelemetry>> = vec![Vec::new()];
        let cfg = AnonymizeConfig {
            mask_mode: MaskMode::Body,
            mask_dilation_px: 4,
            ..Default::default()
        };

        // Start with full person bbox masked.
        let mut mask = vec![0u8; (w * h) as usize];
        for y in 60..420 {
            for x in 200..440 {
                mask[y * w as usize + x] = 1;
            }
        }
        let det = FrameDetections {
            seg_candidates: &[],
            seg_protos: &[],
            pose_detections: &[pose],
            hands_per_subject: &hands,
        };
        shape_mask_for_mode(&mut mask, &tensor, &det, &cfg);

        // Torso remains masked
        assert_eq!(mask[220 * w as usize + 320], 1);
        // Left elbow/wrist/hand unmasked
        assert_eq!(mask[215 * w as usize + 240], 0);
        assert_eq!(mask[275 * w as usize + 215], 0);
        // Face remains masked even though right wrist overlapped it!
        assert_eq!(mask[95 * w as usize + 320], 1);
    }

    #[test]
    fn hand_crop_extract_and_inverse_mapping_roundtrip() {
        assert_zeroize_on_drop::<HandCropTensor>();

        let w = 640u32;
        let h = 480u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        // Paint bright green square centered over palm_cx=419, palm_cy=240
        for y in 230..250 {
            for x in 409..430 {
                let idx = (y * w as usize + x) * 3;
                rgb[idx + 1] = 255;
            }
        }
        let mut raw = RawFrame::new(w, h, 3, 300, rgb);
        let tensor = letterbox_preprocess(&raw);

        // Pose with right elbow=(350, 240), right wrist=(400, 240) -> forearm points +x (rotated 90 deg!)
        let mut pose = make_standing_pose();
        pose.keypoints_model[8] = (350.0, 240.0 + 80.0, 0.95);
        pose.keypoints_model[10] = (400.0, 240.0 + 80.0, 0.95);
        pose.keypoints_model[9].2 = 0.0; // disable left wrist so only right hand crop builds

        let specs = build_hand_crop_specs(&[pose], &tensor);
        assert_eq!(specs.len(), 1);
        let spec = specs[0];
        assert_eq!(spec.side, HandSide::Right);

        let mut crop = extract_hand_crop(&raw, &spec);
        assert_eq!(crop.data.len(), 224 * 224 * 3);
        // Center of crop (112, 112) samples near (palm_cx, palm_cy) = (419, 240), which is green!
        let center_idx = (112 * 224 + 112) * 3;
        assert!(crop.data[center_idx + 1] > 0.5);

        // Inverse map crop center (112, 112) back to source coords
        let mut raw_hand = HandRawOutput {
            landmarks: [(112.0, 112.0, 0.0); NUM_HAND_LANDMARKS],
            presence: 0.9,
        };
        // Point (112, 56) is 0.25 * crop_size along +u (+x) from palm center
        raw_hand.landmarks[9] = (112.0, 56.0, 0.0);

        let mapped = map_hand_landmarks(&spec, &raw_hand, w, h);
        assert_eq!(mapped.landmarks.len(), NUM_HAND_LANDMARKS);
        assert!((mapped.landmarks[0].x * w as f32 - spec.palm_cx).abs() < 1.5);
        assert!((mapped.landmarks[0].y * h as f32 - spec.palm_cy).abs() < 1.5);
        let expected_tip_x = spec.palm_cx + 0.25 * spec.crop_size;
        assert!((mapped.landmarks[9].x * w as f32 - expected_tip_x).abs() < 1.5);
        assert!((mapped.landmarks[9].y * h as f32 - spec.palm_cy).abs() < 1.5);

        crop.zeroize();
        raw.zeroize();
        assert!(crop.data.iter().all(|&f| f == 0.0));
    }

    #[test]
    fn mock_backend_populates_21_point_hands_and_mask_modes() {
        let mut backend = crate::inference::MockBackend::new();
        let make_raw = || RawFrame::new(640, 480, 5, 500, vec![10u8; 640 * 480 * 3]);

        let out_all = process_frame(
            make_raw(),
            &mut backend,
            &AnonymizeConfig {
                mask_mode: MaskMode::All,
                max_inference_ms: 500,
                ..Default::default()
            },
        )
        .expect("All mode");
        let out_body = process_frame(
            make_raw(),
            &mut backend,
            &AnonymizeConfig {
                mask_mode: MaskMode::Body,
                max_inference_ms: 500,
                ..Default::default()
            },
        )
        .expect("Body mode");
        let out_face = process_frame(
            make_raw(),
            &mut backend,
            &AnonymizeConfig {
                mask_mode: MaskMode::Face,
                max_inference_ms: 500,
                ..Default::default()
            },
        )
        .expect("Face mode");

        assert_eq!(out_all.telemetry.mask_mode, MaskMode::All);
        assert_eq!(out_body.telemetry.mask_mode, MaskMode::Body);
        assert_eq!(out_face.telemetry.mask_mode, MaskMode::Face);
        assert!(out_face.masked_pixels < out_body.masked_pixels);
        assert!(out_body.masked_pixels < out_all.masked_pixels);
        assert!(!out_all.telemetry.subjects[0].hands.is_empty());
        assert_eq!(
            out_all.telemetry.subjects[0].hands[0].landmarks.len(),
            NUM_HAND_LANDMARKS
        );
    }

    #[test]
    fn seg_only_face_fallback_protects_overlapping_second_person() {
        let w = 640u32;
        let h = 480u32;
        let raw = RawFrame::new(w, h, 6, 600, vec![20u8; (w * h * 3) as usize]);
        let tensor = letterbox_preprocess(&raw);
        let pose = make_standing_pose();
        // Second person overlaps Pose #1 slightly (IoU ~ 0.155 < 0.25) and has no pose detection.
        let seg_second = SegCandidate {
            bbox: BBox {
                x1: 380.0,
                y1: 180.0, // src y=100
                x2: 540.0,
                y2: 480.0, // src y=400
                confidence: 0.9,
            },
            coeffs: [0.0; NUM_MASK_PROTOS],
        };
        let hands: Vec<Vec<HandTelemetry>> = vec![Vec::new()];
        let det = FrameDetections {
            seg_candidates: &[seg_second],
            seg_protos: &[],
            pose_detections: &[pose],
            hands_per_subject: &hands,
        };

        let mut face_mask = vec![1u8; (w * h) as usize];
        shape_mask_for_mode(
            &mut face_mask,
            &tensor,
            &det,
            &AnonymizeConfig {
                mask_mode: MaskMode::Face,
                mask_dilation_px: 4,
                ..Default::default()
            },
        );
        assert_eq!(face_mask[142 * w as usize + 460], 1);
        assert_eq!(face_mask[320 * w as usize + 460], 0);

        let mut body_mask = vec![0u8; (w * h) as usize];
        shape_mask_for_mode(&mut body_mask, &tensor, &det, &AnonymizeConfig {
            mask_mode: MaskMode::Body,
            mask_dilation_px: 4,
            ..Default::default()
        });
        assert_eq!(body_mask[142 * w as usize + 460], 1);
    }

    #[test]
    fn single_keypoint_head_uses_bbox_scale() {
        let w = 640u32;
        let h = 480u32;
        let raw = RawFrame::new(w, h, 7, 700, vec![20u8; (w * h * 3) as usize]);
        let tensor = letterbox_preprocess(&raw);
        let mut pose = make_standing_pose();
        for k in 1..=6 {
            pose.keypoints_model[k].2 = 0.0;
        }
        let hands: Vec<Vec<HandTelemetry>> = vec![Vec::new()];
        let det = FrameDetections {
            seg_candidates: &[],
            seg_protos: &[],
            pose_detections: &[pose],
            hands_per_subject: &hands,
        };

        let mut mask = vec![1u8; (w * h) as usize];
        shape_mask_for_mode(
            &mut mask,
            &tensor,
            &det,
            &AnonymizeConfig {
                mask_mode: MaskMode::Face,
                mask_dilation_px: 0,
                ..Default::default()
            },
        );
        // bw = 240 -> radius = 52.8; dx = 40 from nose (320, 95) would be unmasked at min-clamp 14.0.
        assert_eq!(mask[95 * w as usize + 360], 1);
    }

    #[test]
    fn mask_mode_parse_strict_rejects_aliases() {
        assert_eq!(MaskMode::parse_strict("all"), Some(MaskMode::All));
        assert_eq!(MaskMode::parse_strict("body"), Some(MaskMode::Body));
        assert_eq!(MaskMode::parse_strict("face"), Some(MaskMode::Face));
        assert_eq!(MaskMode::parse_strict(" body "), Some(MaskMode::Body));

        for bad in [
            "full",
            "face-body",
            "face+body",
            "arms-free",
            "face-only",
            "ALL",
            "Body",
            "Face",
            "",
            "invalid",
        ] {
            assert_eq!(MaskMode::parse_strict(bad), None, "should reject {bad:?}");
        }
    }
}
