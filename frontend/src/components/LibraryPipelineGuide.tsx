import React, { useEffect, useState } from 'react';
import { ScanFace, Sparkles, FolderSearch, HelpCircle } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { ProfileId } from '../types';
import { AnimatedNumber } from './AnimatedNumber';

export interface LibraryPipelineStatus {
  sources: number;
  videos: number;
  unscanned_faces: number;
  unanalyzed: number;
  actress_groups: number;
  unnamed_groups: number;
  pending_reviews: number;
  teach_labels: number;
  review_decisions: number;
  pinned_anchors: number;
  next_step: 'add_folder' | 'folder_scan' | 'face_scan' | 'review_matches' | 'help_grouping' | 'ready' | string;
}

const NEXT_COPY: Record<string, string> = {
  add_folder: 'Add a source folder, then run Scan for new or changed videos.',
  folder_scan: 'Run Scan for new or changed videos so vHotpot can ingest the files.',
  face_scan: 'Run Face Scan next. Folder Scan does not detect faces or build actress groups.',
  review_matches: 'Review close matches. Auto Grouping held these pairs because they look alike but are not clear.',
  help_grouping: 'Name groups, pin clear faces, or teach lookalike pairs so the next Auto Grouping pass has better evidence.',
  ready: 'The library is ready to browse. Re-run a step only when files, models, or your corrections change.',
};

interface LibraryPipelineGuideProps {
  profile: ProfileId;
  epoch: number;
  refreshToken?: number;
  compact?: boolean;
}

export const LibraryPipelineGuide: React.FC<LibraryPipelineGuideProps> = ({
  profile, epoch, refreshToken = 0, compact = false,
}) => {
  const [status, setStatus] = useState<LibraryPipelineStatus | null>(null);
  const [open, setOpen] = useState(!compact);

  useEffect(() => {
    let cancelled = false;
    apiRequest<LibraryPipelineStatus>('/api/library/pipeline')
      .then((res) => {
        if (!cancelled) setStatus(res);
      })
      .catch(() => {
        if (!cancelled) setStatus(null);
      });
    return () => { cancelled = true; };
  }, [profile, epoch, refreshToken]);

  const next = status?.next_step || 'add_folder';

  return (
    <div className="panel library-pipeline" data-testid="library-pipeline-guide">
      <div className="library-pipeline-head">
        <div>
          <h2>How the library is built</h2>
          <p>
            Start with Folder Scan to find videos. For people, run Face Scan and review close matches in Actresses.
            For searchable tags, use Tag existing videos in AI Settings. You can do either independently.
          </p>
        </div>
        <button type="button" className="btn-quiet" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          <HelpCircle size={14} /> {open ? 'Hide details' : 'Show details'}
        </button>
      </div>

      {status && (
        <div className="library-pipeline-status" data-testid="library-pipeline-status">
          <span className="badge"><AnimatedNumber value={status.videos} /> videos</span>
          <span className="badge"><AnimatedNumber value={status.unscanned_faces} /> waiting for Face Scan</span>
          <span className="badge"><AnimatedNumber value={status.actress_groups} /> actress groups</span>
          <span className={`badge ${status.pending_reviews ? 'badge-warn' : ''}`}>
            <AnimatedNumber value={status.pending_reviews} /> close matches to review
          </span>
          <div className="library-pipeline-next">{NEXT_COPY[next] || NEXT_COPY.ready}</div>
        </div>
      )}

      {open && (
        <div className="library-pipeline-steps">
          <section>
            <h3><FolderSearch size={15} /> 1. Folder Scan and Analyze</h3>
            <p>
              <strong>Scan for new or changed videos</strong> finds files, skips clips under 120 seconds, makes thumbnails
              and screenshot sheets, and copies filename tags. It does not run visual AI tagging, Face Scan, or Auto Grouping.
            </p>
            <p>
              <strong>Full Scan and Analyze</strong> revisits every video, rebuilds unlocked previews, rechecks duplicates,
              then re-runs visual tagging if the model is ready. If only the tags need updating,
              use AI Settings → Auto-Tagging → Tag existing videos. Neither path detects faces.
            </p>
            <p className="library-pipeline-when">
              Re-run incremental scan when you add, rename, or replace files. Re-run Full Scan and Analyze when previews
              need a rebuild. Do not use Full Scan just to refresh actress groups.
            </p>
          </section>
          <section>
            <h3><ScanFace size={15} /> 2. Face Scanning</h3>
            <p>
              Face Scan looks through frames and screenshot sheets, saves face crops and embeddings, and updates Video Details
              face thumbnails. <strong>Scan new videos</strong> only visits unscanned or changed files.
              <strong> Scan all videos in folder</strong> revisits that folder after a detector change or missed faces.
            </p>
            <p>
              When Face Scan actually processes at least one video, it finishes with Auto Grouping. If every video was already
              scanned, use Auto-group saved faces for corrections. An interrupted grouping can resume automatically.
            </p>
            <p className="library-pipeline-when">
              Re-run Face Scan after new files are ingested, after a face-model change, or when Video Details is missing scanned faces.
              Folder Scan must run first.
            </p>
          </section>
          <section>
            <h3><Sparkles size={15} /> 3. Auto Grouping</h3>
            <p>
              Auto Grouping uses saved faces only. It builds actress cards, keeps co-stars apart, and holds close lookalikes
              for your review. Full regroup rechecks the catalogue. Incremental matching only places new faces onto existing groups.
            </p>
            <p className="library-pipeline-when">
              Re-run Auto Grouping after you name a group, pin anchors, upload a reference face, mark Not this person,
              review close matches, or change grouping settings. With learning enabled, grouping checks new decisions
              before matching. Skipped pairs stay out of training. These corrections need no new Face Scan.
            </p>
          </section>
        </div>
      )}
    </div>
  );
};
