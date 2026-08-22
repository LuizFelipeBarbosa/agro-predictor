import type { RunProgressResponse } from "../api";

interface ProgressProps {
  progress: RunProgressResponse | null;
}

export default function Progress({ progress }: ProgressProps) {
  if (!progress) return <span className="progress-figure">— / — reviewed</span>;
  const counts = progress.candidate_counts_by_status;
  // Total known candidates is the sum of all four mutually exclusive status buckets.
  const total = counts.available + counts.claimed + counts.reviewed + counts.skipped;
  return (
    <span className="progress-figure" aria-label="Review progress">
      <strong>{counts.reviewed}</strong> / {total} reviewed
    </span>
  );
}
