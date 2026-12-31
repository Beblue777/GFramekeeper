export type ProfileId = 'default' | 'superuser';
export type RatingValue = 'Best' | 'Pretty Good' | 'Decent' | 'Kinda Bad' | null;
export type PageSize = 24 | 48 | 100 | 200;

export const RATING_OPTIONS: Array<'Best' | 'Pretty Good' | 'Decent' | 'Kinda Bad'> = [
  'Best',
  'Pretty Good',
  'Decent',
  'Kinda Bad',
];

export const PAGE_SIZE_OPTIONS: PageSize[] = [24, 48, 100, 200];

export interface ProfileState {
  profile: ProfileId;
  epoch: number;
  superuser_initialized: boolean;
  superuser_unlocked: boolean;
}

export interface LegacyInfo {
  detected: boolean;
  legacy_path?: string;
  video_count?: number;
  actress_count?: number;
  message?: string;
}

export interface SourceFolder {
  id: number;
  path: string;
  name: string;
  status: 'online' | 'offline';
  last_error?: string | null;
  last_scan_at?: number | null;
  video_count: number;
  unreadable_count: number;
}

export interface VideoTag {
  tag: string;
  source: 'manual' | 'metadata' | 'visual';
  status: 'applied' | 'pending' | 'rejected';
  confidence: number;
  model_used?: string | null;
}

export interface SheetMeta {
  cols: number;
  rows: number;
  tile_w: number;
  tile_h: number;
  total_w: number;
  total_h: number;
  panel_count: number;
  interval_sec: number;
  timestamps?: number[];
}

export interface VideoItem {
  id: number;
  source_id: number;
  path: string;
  filename: string;
  title: string;
  ext: string;
  size_bytes: number;
  duration: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  bitrate: number | null;
  video_codec: string | null;
  audio_codec: string | null;
  res_bucket: string;
  watched: boolean;
  rating: RatingValue;
  primary_actress_id: number | null;
  primary_actress_name: string | null;
  primary_actress_locked: boolean;
  thumbnail_rel: string | null;
  thumbnail_locked: boolean;
  thumbnail_search_exhausted: boolean;
  playback_position_sec?: number;
  playback_updated_at?: number | null;
  has_still: boolean;
  still_kind: string | null;
  still_path: string | null;
  has_sheet: boolean;
  sheet_path: string | null;
  sheet_preview_rel: string | null;
  sheet_meta: SheetMeta | null;
  analyzed_model_id: string | null;
  analyzed_models_used: string[];
  tags: VideoTag[];
  added_at: number;
  updated_at: number;
  centroid_sim?: number | null;
  is_outlier?: boolean;
  centroid_crop_rel?: string | null;
  group_rule?: string;
  group_rule_label?: string;
  matched_crop?: string | null;
  match_score?: number | null;
  faces?: Array<{
    observation_id: number;
    actress_id: number | null;
    crop_asset_rel: string;
    pose_yaw?: number;
    pose_pitch?: number;
    det_score?: number;
  }>;
}

export interface ThumbnailCandidate {
  id: number;
  timestamp_sec: number;
  asset_rel: string;
  score: number;
  face_score: number;
  sharpness: number;
  exposure: number;
  is_selected: number;
}

export interface CastMatch {
  actress_id: number;
  name: string;
  is_named: boolean;
  is_primary: boolean;
  confidence: number;
  observation_count: number;
  cover_asset_rel: string | null;
}

export interface ActressFacet {
  id: number;
  display_name: string;
  video_count: number;
}

export interface VideoDetail extends VideoItem {
  thumbnail_candidates: ThumbnailCandidate[];
  sidecars: Array<{ id: number; path: string; kind: string; size_bytes: number; width: number | null; height: number | null }>;
  cast_matches: CastMatch[];
  rejected_tags: string[];
}

export interface ActressItem {
  id: number;
  name: string | null;
  display_name: string;
  is_named: boolean;
  is_favorite: boolean;
  cover_asset_rel: string | null;
  cover_source: string | null;
  cover_locked: boolean;
  video_count: number;
  aliases: string[];
  female_prob?: number | null;
}

export interface PortraitCandidate {
  asset_rel: string;
  source: 'scan' | 'thumbnail';
  source_kind: string;
  video_id: number;
  sharpness?: number;
  title?: string;
  observation_id?: number;
  pinned?: boolean;
  anchor_id?: number | null;
}

export interface AnchorFace {
  id: number;
  actress_id: number;
  observation_id: number | null;
  crop_asset_rel: string | null;
  pose_hint: string | null;
  created_at: number;
}

export interface MergeProvenance {
  winner_id: number;
  absorbed_id: number;
  rule: string;
  score: number;
  max_sim: number;
  anchor_sim: number;
  consensus_sim: number;
  created_at: number;
}

export interface SplitClusterPreview {
  video_ids: number[];
  video_count: number;
  intra_similarity: number;
  sample_crops: string[];
  contains_locked: boolean;
  contains_cover: boolean;
  keep_primary: boolean;
  label: string;
}

export interface SuggestedMerge {
  revision?: string;
  crop_videos_a?: Record<string, { id: number; filename: string; title: string }>;
  crop_videos_b?: Record<string, { id: number; filename: string; title: string }>;
  id: number;
  actress_a: number;
  actress_b: number;
  name_a: string;
  name_b: string;
  named_a?: boolean;
  named_b?: boolean;
  videos_a: number;
  videos_b: number;
  score: number;
  reason: string;
  reason_label?: string;
  crop_a: string | null;
  crop_b: string | null;
  crops_a?: string[];
  crops_b?: string[];
  video_a?: { id: number; filename: string; title: string } | null;
  video_b?: { id: number; filename: string; title: string } | null;
  uncertainty?: number;
  compare_pairs?: Array<{
    crop_a: string | null;
    crop_b: string | null;
    pose_delta?: number | null;
  }>;
}

export interface ReviewHistoryItem {
  id: number;
  kind: string;
  suggestion_id?: number | null;
  actress_a?: number | null;
  actress_b?: number | null;
  created_at: number;
  reversed: boolean;
}

export interface ReviewLearningStats {
  new_labels: number;
  retrain_recommended: boolean;
  label_counter_text: string;
  wrong_merge_corrections_this_week: number;
  videos_auto_assigned: number;
  videos_corrected: number;
}

export interface SavedCollection {
  id: number;
  name: string;
  filters: CatalogueFilterState;
}

export interface CatalogueFilterState {
  q: string;
  source_id: number | null;
  keyword: string;
  ext: string;
  duration_min: string;
  duration_max: string;
  resolution: string;
  actress_id: number | null;
  uncredited: boolean;
  watched: string;
  rating: string;
  sort_by: string;
  sort_dir: 'asc' | 'desc';
  group_by_actress: boolean;
  continue_watching: boolean;
}

export interface JobRecord {
  id: string;
  profile: ProfileId;
  job_type: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  stage: string;
  progress: number;
  summary: Record<string, any>;
  error?: string | null;
  started_at: number;
  finished_at?: number | null;
}

export interface FaceEnsembleStack {
  detector: string;
  scrfd_ready: boolean;
  w600k_ready: boolean;
  adaface_ready: boolean;
  occluder_ready: boolean;
  role_filter_ready: boolean;
  backbones: string[];
  providers: string[];
  active_provider: string;
}

export interface ModelPack {
  id: string;
  name: string;
  version: string;
  installed_version: string | null;
  family: string;
  tagger_category?: string;
  tasks: string[];
  purpose: string;
  best_use_case: string;
  license_name: string;
  bundled_eligible: boolean;
  is_included?: boolean;
  approx_disk_mb: number;
  approx_vram_mb: number;
  approx_ram_mb: number;
  component_models: string[];
  ready: boolean;
  state: string;
  source_location: string | null;
  deprecated?: boolean;
  installed_bytes?: number;
  can_uninstall?: boolean;
  update_available: boolean;
  update_reason?: string | null;
  remote_available?: boolean | null;
  remote_status?: string | null;
  remote_checked_at?: number | null;
  remote_size_bytes?: number | null;
  missing_files: string[];
  corrupt_files: string[];
  total_download_bytes: number;
}

export interface DownloadStatus {
  pack_id: string;
  state: 'Not Installed' | 'Connecting' | 'Downloading' | 'Verifying' | 'Ready' | 'Paused' | 'Failed';
  current_file: string;
  file_index: number;
  file_count: number;
  bytes_received: number;
  bytes_total: number;
  percent: number;
  speed_bps: number;
  error?: string | null;
  updated_at?: number;
}

export interface DuplicateGroup {
  group_id: string;
  kind: 'exact' | 'reencode';
  label: string;
  sha256?: string;
  avg_hamming?: number;
  suggestion: {
    suggested_video_id: number | null;
    is_tie: boolean;
    reason: string;
  };
  items: VideoItem[];
}
