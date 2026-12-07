use std::path::Path;

use anyhow::Result;
use clap::ValueEnum;

use crate::anonymize::{
    HAND_MODEL_SIZE, HandCropTensor, HandRawOutput, InferenceBackend, InputTensor, NUM_ANCHORS,
    NUM_COCO_CLASSES, NUM_HAND_LANDMARKS, NUM_KEYPOINTS, NUM_MASK_PROTOS, PROTO_SIZE, RawOutputs,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackendKind {
    Mock,
    Cpu,
    Tensorrt,
}

/// Deterministic moving synthetic detection backend for offline tests and smoke runs.
pub struct MockBackend {
    frame_counter: u64,
}

impl MockBackend {
    pub fn new() -> Self {
        Self { frame_counter: 0 }
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for MockBackend {
    fn infer(&mut self, _input: &InputTensor) -> Result<RawOutputs> {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let phase = ((self.frame_counter % 120) as f32 / 120.0) * std::f32::consts::TAU;
        let cx = 320.0 + 90.0 * phase.sin();
        let cy = 320.0;
        let box_w = 180.0;
        let box_h = 340.0;

        let mut seg_boxes = vec![0.0f32; (4 + NUM_COCO_CLASSES + NUM_MASK_PROTOS) * NUM_ANCHORS];
        let mut seg_protos = vec![-8.0f32; NUM_MASK_PROTOS * PROTO_SIZE * PROTO_SIZE];
        let mut pose_boxes = vec![0.0f32; (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS];

        // Anchor 0: moving person detection in 640x640 model coordinates
        seg_boxes[0] = cx;
        seg_boxes[NUM_ANCHORS] = cy;
        seg_boxes[2 * NUM_ANCHORS] = box_w;
        seg_boxes[3 * NUM_ANCHORS] = box_h;
        seg_boxes[4 * NUM_ANCHORS] = 0.94;
        seg_boxes[(4 + NUM_COCO_CLASSES) * NUM_ANCHORS] = 1.0;

        // Paint an approximate human silhouette (head + torso + legs) in proto channel 0
        let proto_scale = PROTO_SIZE as f32 / 640.0;
        let pcx = cx * proto_scale;
        let pcy = cy * proto_scale;
        for py in 0..PROTO_SIZE {
            for px in 0..PROTO_SIZE {
                let dx = px as f32 - pcx;
                let dy = py as f32 - pcy;
                let in_head = (dx * dx + (dy + 30.0) * (dy + 30.0)) <= 10.0 * 10.0;
                let in_torso = dx.abs() <= 14.0 && (-20.0..=16.0).contains(&dy);
                let in_legs =
                    (dx.abs() >= 3.0 && dx.abs() <= 12.0) && (16.0..=40.0).contains(&dy);
                if in_head || in_torso || in_legs {
                    seg_protos[py * PROTO_SIZE + px] = 8.0;
                }
            }
        }

        // Anchor 0: matching 17 COCO keypoints
        pose_boxes[0] = cx;
        pose_boxes[NUM_ANCHORS] = cy;
        pose_boxes[2 * NUM_ANCHORS] = box_w;
        pose_boxes[3 * NUM_ANCHORS] = box_h;
        pose_boxes[4 * NUM_ANCHORS] = 0.93;

        let kp_offsets: [(f32, f32); NUM_KEYPOINTS] = [
            (0.0, -125.0),   // 0 nose
            (-10.0, -132.0), // 1 left_eye
            (10.0, -132.0),  // 2 right_eye
            (-20.0, -125.0), // 3 left_ear
            (20.0, -125.0),  // 4 right_ear
            (-42.0, -78.0),  // 5 left_shoulder
            (42.0, -78.0),   // 6 right_shoulder
            (-64.0, -25.0),  // 7 left_elbow
            (64.0, -25.0),   // 8 right_elbow
            (-76.0, 22.0),   // 9 left_wrist
            (76.0, 22.0),    // 10 right_wrist
            (-28.0, 35.0),   // 11 left_hip
            (28.0, 35.0),    // 12 right_hip
            (-30.0, 95.0),   // 13 left_knee
            (30.0, 95.0),    // 14 right_knee
            (-32.0, 152.0),  // 15 left_ankle
            (32.0, 152.0),   // 16 right_ankle
        ];

        for (k, &(ox, oy)) in kp_offsets.iter().enumerate() {
            let base = (5 + k * 3) * NUM_ANCHORS;
            pose_boxes[base] = (cx + ox).clamp(0.0, 639.0);
            pose_boxes[base + NUM_ANCHORS] = (cy + oy).clamp(0.0, 639.0);
            pose_boxes[base + 2 * NUM_ANCHORS] = 0.95;
        }

        Ok(RawOutputs {
            seg_boxes,
            seg_protos,
            pose_boxes,
        })
    }

    fn has_hand_model(&self) -> bool {
        true
    }

    fn infer_hand(&mut self, _crop: &HandCropTensor) -> Result<Option<HandRawOutput>> {
        // Deterministic 21-point open hand spread inside 224x224 crop space
        let mut landmarks = [(0.0f32, 0.0f32, 0.0f32); NUM_HAND_LANDMARKS];
        let pts: [(f32, f32); NUM_HAND_LANDMARKS] = [
            (112.0, 178.0), // 0 wrist
            (84.0, 162.0),  // 1 thumb_cmc
            (66.0, 140.0),  // 2 thumb_mcp
            (54.0, 120.0),  // 3 thumb_ip
            (44.0, 102.0),  // 4 thumb_tip
            (92.0, 118.0),  // 5 index_mcp
            (86.0, 90.0),   // 6 index_pip
            (82.0, 70.0),   // 7 index_dip
            (80.0, 52.0),   // 8 index_tip
            (108.0, 112.0), // 9 middle_mcp
            (108.0, 82.0),  // 10 middle_pip
            (108.0, 60.0),  // 11 middle_dip
            (108.0, 42.0),  // 12 middle_tip
            (124.0, 116.0), // 13 ring_mcp
            (128.0, 88.0),  // 14 ring_pip
            (130.0, 68.0),  // 15 ring_dip
            (132.0, 50.0),  // 16 ring_tip
            (140.0, 126.0), // 17 pinky_mcp
            (148.0, 104.0), // 18 pinky_pip
            (154.0, 88.0),  // 19 pinky_dip
            (160.0, 74.0),  // 20 pinky_tip
        ];
        for (i, &(x, y)) in pts.iter().enumerate() {
            landmarks[i] = (x, y, 0.0);
        }
        Ok(Some(HandRawOutput {
            landmarks,
            presence: 0.96,
        }))
    }
}

#[cfg(feature = "ort-cpu")]
pub struct OrtCpuBackend {
    seg_session: ort::session::Session,
    pose_session: ort::session::Session,
    hand_session: Option<ort::session::Session>,
}

#[cfg(feature = "ort-cpu")]
impl OrtCpuBackend {
    pub fn load(models_dir: &Path, ort_dylib: Option<&Path>, enable_hands: bool) -> Result<Self> {
        let dylib_path = ort_dylib
            .map(|p| p.to_path_buf())
            .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(std::path::PathBuf::from))
            .unwrap_or_else(|| std::path::PathBuf::from("libonnxruntime.so"));

        tracing::info!(dylib = %dylib_path.display(), "Initializing ONNX Runtime dynamically");
        let env = ort::init_from(&dylib_path)
            .map_err(|e| {
                anyhow::anyhow!(
                    "Failed to load ONNX Runtime from {}: {e}",
                    dylib_path.display()
                )
            })?
            .with_name("edge-anonymizer")
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to build ORT environment: {e}"))?;

        let seg_path = models_dir.join("yolov8n-seg.onnx");
        let pose_path = models_dir.join("yolov8n-pose.onnx");
        let hand_path = models_dir.join("hand_landmarks_detector.onnx");

        let seg_session = ort::session::Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("ORT SessionBuilder failed: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("ORT intra threads config failed: {e}"))?
            .commit_from_file(&seg_path)
            .map_err(|e| anyhow::anyhow!("Failed to load {}: {e}", seg_path.display()))?;

        let pose_session = ort::session::Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("ORT SessionBuilder failed: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("ORT intra threads config failed: {e}"))?
            .commit_from_file(&pose_path)
            .map_err(|e| anyhow::anyhow!("Failed to load {}: {e}", pose_path.display()))?;

        let hand_session = if enable_hands && hand_path.exists() {
            match ort::session::Session::builder(&env)
                .map_err(|e| anyhow::anyhow!("ORT hand SessionBuilder failed: {e}"))
                .and_then(|b| {
                    b.with_intra_threads(4)
                        .map_err(|e| anyhow::anyhow!("ORT hand intra threads config failed: {e}"))
                })
                .and_then(|mut b| {
                    b.commit_from_file(&hand_path)
                        .map_err(|e| anyhow::anyhow!("Failed to load {}: {e}", hand_path.display()))
                }) {
                Ok(sess) => {
                    tracing::info!(model = %hand_path.display(), "Loaded 21-point hand landmark ONNX model");
                    Some(sess)
                }
                Err(err) => {
                    tracing::warn!(
                        model = %hand_path.display(),
                        %err,
                        "Failed to load optional 21-point hand landmark model; 21-point hand detection disabled"
                    );
                    None
                }
            }
        } else {
            if enable_hands {
                tracing::info!(
                    model = %hand_path.display(),
                    "Optional hand landmark model not found; 21-point hand detection disabled"
                );
            }
            None
        };

        Ok(Self {
            seg_session,
            pose_session,
            hand_session,
        })
    }
}

#[cfg(feature = "ort-cpu")]
impl InferenceBackend for OrtCpuBackend {
    fn infer(&mut self, input: &InputTensor) -> Result<RawOutputs> {
        let shape = [
            1usize,
            3,
            input.model_height as usize,
            input.model_width as usize,
        ];

        let seg_input = ort::value::TensorRef::from_array_view((shape, input.data.as_slice()))
            .map_err(|e| anyhow::anyhow!("ORT tensor view error: {e}"))?;
        let seg_outputs = self
            .seg_session
            .run(ort::inputs![seg_input])
            .map_err(|e| anyhow::anyhow!("ORT seg inference failed: {e}"))?;

        let mut seg_boxes: Option<Vec<f32>> = None;
        let mut seg_protos: Option<Vec<f32>> = None;
        for (_, val) in seg_outputs.iter() {
            let (out_shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("ORT seg output extract failed: {e}"))?;
            let dims: &[i64] = out_shape;
            if dims == [1, 116, 8400] {
                seg_boxes = Some(data.to_vec());
            } else if dims == [1, 32, 160, 160] {
                seg_protos = Some(data.to_vec());
            }
        }

        let seg_boxes = seg_boxes
            .ok_or_else(|| anyhow::anyhow!("yolov8n-seg missing [1, 116, 8400] output"))?;
        let seg_protos = seg_protos
            .ok_or_else(|| anyhow::anyhow!("yolov8n-seg missing [1, 32, 160, 160] output"))?;

        let pose_input = ort::value::TensorRef::from_array_view((shape, input.data.as_slice()))
            .map_err(|e| anyhow::anyhow!("ORT tensor view error: {e}"))?;
        let pose_outputs = self
            .pose_session
            .run(ort::inputs![pose_input])
            .map_err(|e| anyhow::anyhow!("ORT pose inference failed: {e}"))?;
        let (pose_shape, pose_data) = pose_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("ORT pose output extract failed: {e}"))?;
        let pose_dims: &[i64] = pose_shape;
        if pose_dims != [1, 56, 8400] {
            anyhow::bail!("yolov8n-pose unexpected output shape: {:?}", pose_dims);
        }

        Ok(RawOutputs {
            seg_boxes,
            seg_protos,
            pose_boxes: pose_data.to_vec(),
        })
    }

    fn has_hand_model(&self) -> bool {
        self.hand_session.is_some()
    }

    fn infer_hand(&mut self, crop: &HandCropTensor) -> Result<Option<HandRawOutput>> {
        let Some(session) = self.hand_session.as_mut() else {
            return Ok(None);
        };
        let shape = [
            1usize,
            HAND_MODEL_SIZE as usize,
            HAND_MODEL_SIZE as usize,
            3,
        ];
        let hand_input = ort::value::TensorRef::from_array_view((shape, crop.data.as_slice()))
            .map_err(|e| anyhow::anyhow!("ORT hand tensor view error: {e}"))?;
        let outputs = session
            .run(ort::inputs![hand_input])
            .map_err(|e| anyhow::anyhow!("ORT hand inference failed: {e}"))?;

        let mut landmarks = [(0.0f32, 0.0f32, 0.0f32); NUM_HAND_LANDMARKS];
        let mut have_landmarks = false;
        let mut presence: Option<f32> = None;

        for (name, val) in outputs.iter() {
            let (out_shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("ORT hand output extract failed: {e}"))?;
            let dims: &[i64] = out_shape;
            match name {
                "Identity" if dims == [1, 63] || data.len() == NUM_HAND_LANDMARKS * 3 => {
                    for (i, slot) in landmarks.iter_mut().enumerate() {
                        *slot = (data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
                    }
                    have_landmarks = true;
                }
                "Identity_1" if dims == [1, 1] || data.len() == 1 => {
                    presence = Some(data[0]);
                }
                _ => {}
            }
        }

        anyhow::ensure!(
            have_landmarks,
            "hand_landmarks_detector missing Identity [1, 63] output"
        );
        Ok(Some(HandRawOutput {
            landmarks,
            presence: presence.unwrap_or(0.0),
        }))
    }
}

#[cfg(feature = "tensorrt")]
mod trt_ffi {
    use std::ffi::{c_char, c_int};

    #[repr(C)]
    pub struct TrtRunner {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn trt_runner_create(
            seg_onnx: *const c_char,
            pose_onnx: *const c_char,
            hand_onnx: *const c_char,
            cache_dir: *const c_char,
            use_fp16: c_int,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut TrtRunner;

        pub fn trt_runner_has_hand(runner: *const TrtRunner) -> c_int;

        pub fn trt_runner_infer(
            runner: *mut TrtRunner,
            input_nchw: *const f32,
            seg_boxes_out: *mut f32,
            seg_protos_out: *mut f32,
            pose_boxes_out: *mut f32,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn trt_runner_infer_hand(
            runner: *mut TrtRunner,
            crop_nhwc: *const f32,
            landmarks_out: *mut f32,
            presence_out: *mut f32,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn trt_runner_destroy(runner: *mut TrtRunner);
    }
}

#[cfg(feature = "tensorrt")]
pub struct TensorRtBackend {
    runner: std::ptr::NonNull<trt_ffi::TrtRunner>,
    has_hand: bool,
}

#[cfg(feature = "tensorrt")]
unsafe impl Send for TensorRtBackend {}

#[cfg(feature = "tensorrt")]
impl TensorRtBackend {
    fn c_err_string(buf: &[std::ffi::c_char]) -> String {
        // SAFETY: buffer is zero-initialized and snprintf null-terminates when non-empty.
        let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        cstr.to_string_lossy().into_owned()
    }

    pub fn load(models_dir: &Path, trt_cache_dir: &Path, enable_hands: bool) -> Result<Self> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let seg_path = models_dir.join("yolov8n-seg.onnx");
        let pose_path = models_dir.join("yolov8n-pose.onnx");
        let hand_path = models_dir.join("hand_landmarks_detector.onnx");
        let use_hand = enable_hands && hand_path.exists();

        let c_seg = CString::new(seg_path.as_os_str().as_bytes())?;
        let c_pose = CString::new(pose_path.as_os_str().as_bytes())?;
        let c_hand = if use_hand {
            CString::new(hand_path.as_os_str().as_bytes())?
        } else {
            CString::new("")?
        };
        let c_cache = CString::new(trt_cache_dir.as_os_str().as_bytes())?;

        tracing::info!(
            seg = %seg_path.display(),
            pose = %pose_path.display(),
            hand = if use_hand { hand_path.display().to_string() } else { "disabled".to_string() },
            cache_dir = %trt_cache_dir.display(),
            "Loading or building TensorRT FP16 engines in volatile RAM cache"
        );

        let mut err_buf = vec![0 as std::ffi::c_char; 1024];
        let ptr = unsafe {
            trt_ffi::trt_runner_create(
                c_seg.as_ptr(),
                c_pose.as_ptr(),
                c_hand.as_ptr(),
                c_cache.as_ptr(),
                1,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        let runner = std::ptr::NonNull::new(ptr).ok_or_else(|| {
            anyhow::anyhow!("TensorRT initialization failed: {}", Self::c_err_string(&err_buf))
        })?;
        let has_hand = unsafe { trt_ffi::trt_runner_has_hand(runner.as_ptr()) != 0 };

        Ok(Self { runner, has_hand })
    }
}

#[cfg(feature = "tensorrt")]
impl InferenceBackend for TensorRtBackend {
    fn infer(&mut self, input: &InputTensor) -> Result<RawOutputs> {
        let expected_in = 3 * 640 * 640;
        anyhow::ensure!(
            input.data.len() == expected_in,
            "Unexpected input tensor length {} (expected {})",
            input.data.len(),
            expected_in
        );

        let mut seg_boxes = vec![0.0f32; 116 * NUM_ANCHORS];
        let mut seg_protos = vec![0.0f32; NUM_MASK_PROTOS * PROTO_SIZE * PROTO_SIZE];
        let mut pose_boxes = vec![0.0f32; (5 + NUM_KEYPOINTS * 3) * NUM_ANCHORS];
        let mut err_buf = vec![0 as std::ffi::c_char; 1024];

        let rc = unsafe {
            trt_ffi::trt_runner_infer(
                self.runner.as_ptr(),
                input.data.as_ptr(),
                seg_boxes.as_mut_ptr(),
                seg_protos.as_mut_ptr(),
                pose_boxes.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if rc != 0 {
            anyhow::bail!("TensorRT inference failed: {}", Self::c_err_string(&err_buf));
        }

        Ok(RawOutputs {
            seg_boxes,
            seg_protos,
            pose_boxes,
        })
    }

    fn has_hand_model(&self) -> bool {
        self.has_hand
    }

    fn infer_hand(&mut self, crop: &HandCropTensor) -> Result<Option<HandRawOutput>> {
        if !self.has_hand {
            return Ok(None);
        }
        let expected_in = (HAND_MODEL_SIZE * HAND_MODEL_SIZE * 3) as usize;
        anyhow::ensure!(
            crop.data.len() == expected_in,
            "Unexpected hand crop tensor length {} (expected {})",
            crop.data.len(),
            expected_in
        );

        let mut landmarks_flat = [0.0f32; NUM_HAND_LANDMARKS * 3];
        let mut presence = 0.0f32;
        let mut err_buf = vec![0 as std::ffi::c_char; 1024];

        let rc = unsafe {
            trt_ffi::trt_runner_infer_hand(
                self.runner.as_ptr(),
                crop.data.as_ptr(),
                landmarks_flat.as_mut_ptr(),
                &mut presence,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if rc != 0 {
            anyhow::bail!("TensorRT hand inference failed: {}", Self::c_err_string(&err_buf));
        }

        let mut landmarks = [(0.0f32, 0.0f32, 0.0f32); NUM_HAND_LANDMARKS];
        for (i, slot) in landmarks.iter_mut().enumerate() {
            *slot = (
                landmarks_flat[i * 3],
                landmarks_flat[i * 3 + 1],
                landmarks_flat[i * 3 + 2],
            );
        }
        Ok(Some(HandRawOutput {
            landmarks,
            presence,
        }))
    }
}

#[cfg(feature = "tensorrt")]
impl Drop for TensorRtBackend {
    fn drop(&mut self) {
        unsafe {
            trt_ffi::trt_runner_destroy(self.runner.as_ptr());
        }
    }
}

pub fn create_backend(
    kind: BackendKind,
    models_dir: &Path,
    trt_cache_dir: &Path,
    ort_dylib: Option<&Path>,
    enable_hands: bool,
) -> Result<Box<dyn InferenceBackend>> {
    match kind {
        BackendKind::Mock => {
            let _ = (models_dir, trt_cache_dir, ort_dylib, enable_hands);
            Ok(Box::new(MockBackend::new()))
        }
        BackendKind::Cpu => {
            #[cfg(feature = "ort-cpu")]
            {
                let _ = trt_cache_dir;
                Ok(Box::new(OrtCpuBackend::load(
                    models_dir,
                    ort_dylib,
                    enable_hands,
                )?))
            }
            #[cfg(not(feature = "ort-cpu"))]
            {
                let _ = (models_dir, trt_cache_dir, ort_dylib, enable_hands);
                anyhow::bail!("Binary compiled without `ort-cpu` feature")
            }
        }
        BackendKind::Tensorrt => {
            #[cfg(feature = "tensorrt")]
            {
                let _ = ort_dylib;
                Ok(Box::new(TensorRtBackend::load(
                    models_dir,
                    trt_cache_dir,
                    enable_hands,
                )?))
            }
            #[cfg(not(feature = "tensorrt"))]
            {
                let _ = (models_dir, trt_cache_dir, ort_dylib, enable_hands);
                anyhow::bail!("Binary compiled without `tensorrt` feature")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anonymize::{
        RawFrame, decode_pose_detections, decode_seg_candidates, letterbox_preprocess,
    };

    #[test]
    fn mock_backend_produces_valid_shapes_and_detections() {
        let mut backend = MockBackend::new();
        let raw = RawFrame::new(640, 480, 1, 1000, vec![32u8; 640 * 480 * 3]);
        let tensor = letterbox_preprocess(&raw);

        let out = backend.infer(&tensor).unwrap();
        assert_eq!(out.seg_boxes.len(), 116 * 8400);
        assert_eq!(out.seg_protos.len(), 32 * 160 * 160);
        assert_eq!(out.pose_boxes.len(), 56 * 8400);

        let segs = decode_seg_candidates(&out.seg_boxes, 0.35, 0.45);
        let poses = decode_pose_detections(&out.pose_boxes, 0.35, 0.45);
        assert_eq!(segs.len(), 1);
        assert_eq!(poses.len(), 1);
    }

    #[cfg(feature = "ort-cpu")]
    fn load_ppm_p6(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
        let bytes = std::fs::read(path)?;
        let mut idx = 0usize;
        let next_token = |pos: &mut usize| -> Result<String> {
            while *pos < bytes.len() {
                if bytes[*pos] == b'#' {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                } else if bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                } else {
                    break;
                }
            }
            let start = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if start == *pos {
                anyhow::bail!("Unexpected EOF reading PPM header");
            }
            Ok(String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
        };

        let magic = next_token(&mut idx)?;
        anyhow::ensure!(magic == "P6", "Expected P6 PPM, got {magic}");
        let width: u32 = next_token(&mut idx)?.parse()?;
        let height: u32 = next_token(&mut idx)?.parse()?;
        let maxval: u32 = next_token(&mut idx)?.parse()?;
        anyhow::ensure!(maxval == 255, "Expected PPM maxval 255, got {maxval}");

        // Skip single whitespace delimiter before binary pixel payload.
        if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let expected = (width * height * 3) as usize;
        anyhow::ensure!(
            bytes.len() >= idx + expected,
            "Truncated PPM payload: got {} bytes, need {}",
            bytes.len().saturating_sub(idx),
            expected
        );
        Ok((width, height, bytes[idx..idx + expected].to_vec()))
    }

    #[cfg(feature = "ort-cpu")]
    #[test]
    #[ignore = "Requires EDGE_ANON_MODELS_DIR and EDGE_ANON_TEST_PPM on host"]
    fn real_onnx_models_detect_and_anonymize() {
        use std::io::Write;
        use crate::anonymize::{AnonymizeConfig, process_frame};

        let models_dir = std::path::PathBuf::from(
            std::env::var("EDGE_ANON_MODELS_DIR")
                .expect("EDGE_ANON_MODELS_DIR must point to directory containing yolov8n-*.onnx"),
        );
        let ppm_path = std::path::PathBuf::from(
            std::env::var("EDGE_ANON_TEST_PPM")
                .expect("EDGE_ANON_TEST_PPM must point to a binary P6 PPM image"),
        );

        let (width, height, rgb) = load_ppm_p6(&ppm_path).expect("valid P6 PPM input");
        let raw = RawFrame::new(width, height, 1, 1_000_000, rgb);

        let mut backend = OrtCpuBackend::load(&models_dir, None, true).expect("ORT CPU backend loaded");
        let cfg = AnonymizeConfig {
            max_inference_ms: 5000,
            ..Default::default()
        };

        let outcome = process_frame(raw, &mut backend, &cfg)
            .expect("real ONNX models must succeed within generous CPU test budget");

        eprintln!(
            "real_onnx_models_detect_and_anonymize: {}x{} infer_ms={} total_ms={} subjects={} masked_pixels={}",
            width,
            height,
            outcome.infer_ms,
            outcome.total_ms,
            outcome.telemetry.subject_count,
            outcome.masked_pixels
        );

        assert!(
            outcome.telemetry.subject_count >= 1,
            "expected at least 1 detected subject"
        );
        assert!(
            outcome.masked_pixels > 1000,
            "expected >1000 masked pixels, got {}",
            outcome.masked_pixels
        );
        for (expected_idx, subj) in outcome.telemetry.subjects.iter().enumerate() {
            assert_eq!(subj.subject_index, expected_idx);
            assert_eq!(subj.upper_body.len(), 11);
            assert_eq!(subj.full_body.len(), 17);
            for kp in &subj.full_body {
                assert!((0.0..=1.0).contains(&kp.x));
                assert!((0.0..=1.0).contains(&kp.y));
                assert!((0.0..=1.0).contains(&kp.confidence));
            }
        }

        if let Ok(out_path) = std::env::var("EDGE_ANON_AUDIT_OUT_PPM") {
            let mut file = std::fs::File::create(&out_path).expect("create audit out PPM");
            write!(file, "P6\n{} {}\n255\n", outcome.anonymized.width, outcome.anonymized.height)
                .unwrap();
            file.write_all(&outcome.anonymized.data).unwrap();
        }
    }
}
