#!/usr/bin/env python3
"""
CLI entry point for the QA pipeline.

Usage:
    python scripts/run_qa.py process --input-dir ./data/pairs
    python scripts/run_qa.py report --batch-id 20240101_120000
    python scripts/run_qa.py sample --batch-id 20240101_120000 --output-dir ./review
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from rich.table import Table

from src.pipeline import Pipeline, AudioTranscriptPair
from src.reporting.dashboard import Dashboard
from src.sampling.sampler import Sampler
from src.utils.db import init_db, get_session


console = Console()


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Synthetic Data QA Pipeline - Quality assurance for audio-transcript pairs."""
    pass


@cli.command()
@click.option("--input-dir", "-i", required=True, help="Directory containing audio-transcript pairs")
@click.option("--transcript-dir", "-t", default=None, help="Separate directory for transcripts (optional)")
@click.option("--audio-ext", default=".wav", help="Audio file extension")
@click.option("--transcript-ext", default=".txt", help="Transcript file extension")
@click.option("--batch-id", "-b", default=None, help="Batch identifier (auto-generated if not provided)")
@click.option("--no-alignment", is_flag=True, help="Skip ASR alignment (Stage 2)")
@click.option("--model-size", default="base", type=click.Choice(["tiny", "base", "small", "medium", "large"]))
@click.option("--workers", "-w", default=4, help="Number of parallel workers")
@click.option("--no-save", is_flag=True, help="Don't save results to database")
def process(input_dir, transcript_dir, audio_ext, transcript_ext, batch_id, no_alignment, model_size, workers, no_save):
    """Process audio-transcript pairs through the QA pipeline."""
    
    console.print(f"[bold]Processing pairs from:[/bold] {input_dir}")
    
    pipeline = Pipeline(
        use_alignment=not no_alignment,
        asr_model_size=model_size,
        max_workers=workers,
    )
    
    try:
        results = pipeline.process_directory(
            audio_dir=input_dir,
            transcript_dir=transcript_dir,
            audio_extension=audio_ext,
            transcript_extension=transcript_ext,
            batch_id=batch_id,
            save_to_db=not no_save,
        )
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    
    table = Table(title="QA Results Summary")
    table.add_column("Bucket", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Percentage", justify="right")
    
    bucket_counts = {}
    for r in results:
        bucket = r.scoring_result.bucket.value
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
    
    total = len(results)
    for bucket, count in sorted(bucket_counts.items()):
        pct = f"{count/total*100:.1f}%"
        table.add_row(bucket, str(count), pct)
    
    table.add_row("Total", str(total), "100%", style="bold")
    
    console.print(table)
    
    avg_score = sum(r.scoring_result.overall_score for r in results) / total if total else 0
    console.print(f"\n[bold]Average score:[/bold] {avg_score:.3f}")


@cli.command()
@click.option("--batch-id", "-b", default=None, help="Batch to report on (all if not specified)")
@click.option("--format", "-f", default="text", type=click.Choice(["text", "json"]))
@click.option("--output", "-o", default=None, help="Output file (stdout if not specified)")
def report(batch_id, format, output):
    """Generate QA report for a batch."""
    
    init_db()
    session = get_session()
    
    dashboard = Dashboard()
    report_text = dashboard.generate_report(session, batch_id=batch_id, format=format)
    
    if output:
        Path(output).write_text(report_text)
        console.print(f"Report saved to {output}")
    else:
        console.print(report_text)
    
    session.close()


@cli.command()
@click.option("--batch-id", "-b", default=None, help="Batch to sample from")
@click.option("--output-dir", "-o", required=True, help="Directory to export samples")
@click.option("--strategy", "-s", default="stratified", type=click.Choice(["stratified", "active"]))
@click.option("--count", "-n", default=40, help="Number of samples (for active strategy)")
def sample(batch_id, output_dir, strategy, count):
    """Select samples for human review."""
    
    init_db()
    session = get_session()
    
    sampler = Sampler()
    
    if strategy == "stratified":
        sample_set = sampler.stratified_sample(session, batch_id=batch_id)
    else:
        sample_set = sampler.active_sample(session, count=count, batch_id=batch_id)
    
    manifest_path = sampler.export_for_review(sample_set, output_dir)
    
    console.print(f"[bold]Exported {sample_set.total_count} samples[/bold]")
    console.print(f"Strategy: {sample_set.strategy}")
    console.print(f"Manifest: {manifest_path}")
    
    table = Table(title="Samples by Bucket")
    table.add_column("Bucket", style="cyan")
    table.add_column("Count", justify="right")
    
    for bucket, count in sample_set.bucket_counts.items():
        table.add_row(bucket, str(count))
    
    console.print(table)
    
    session.close()


@cli.command()
def init():
    """Initialize the database."""
    
    engine = init_db()
    console.print("[green]Database initialized successfully![/green]")
    console.print(f"Database URL: {engine.url}")


@cli.command()
@click.argument("audio_path")
@click.argument("transcript_path")
@click.option("--no-alignment", is_flag=True, help="Skip ASR alignment")
@click.option("--model-size", default="base", type=click.Choice(["tiny", "base", "small", "medium", "large"]))
def validate_single(audio_path, transcript_path, no_alignment, model_size):
    """Validate a single audio-transcript pair (for testing)."""
    
    pipeline = Pipeline(
        use_alignment=not no_alignment,
        asr_model_size=model_size,
    )
    
    pair = AudioTranscriptPair(
        audio_path=audio_path,
        transcript_path=transcript_path,
    )
    
    result = pipeline.process_single(pair)
    sr = result.scoring_result
    
    console.print(f"\n[bold]File ID:[/bold] {result.file_id}")
    console.print(f"[bold]Bucket:[/bold] {sr.bucket.value}")
    console.print(f"[bold]Score:[/bold] {sr.overall_score:.3f}")
    console.print(f"[bold]Processing time:[/bold] {result.processing_time_ms}ms")
    console.print(f"[bold]Stages completed:[/bold] {', '.join(result.stages_completed)}")
    
    if sr.all_error_codes:
        console.print(f"\n[bold red]Error codes:[/bold red]")
        for code in sr.all_error_codes:
            console.print(f"  - {code}")
    
    if sr.transcript_result:
        console.print(f"\n[bold]Transcript:[/bold]")
        console.print(f"  Style pass: {sr.transcript_result.style_pass}")
        console.print(f"  Quality score: {sr.transcript_result.text_quality_score:.3f}")
    
    if sr.audio_result:
        console.print(f"\n[bold]Audio:[/bold]")
        console.print(f"  Duration: {sr.audio_result.duration_sec:.2f}s")
        console.print(f"  Speech ratio: {sr.audio_result.speech_ratio:.2f}")
        console.print(f"  Audio pass: {sr.audio_result.audio_pass}")
    
    if sr.alignment_result:
        console.print(f"\n[bold]Alignment:[/bold]")
        console.print(f"  WER: {sr.alignment_result.wer:.2%}")
        console.print(f"  CER: {sr.alignment_result.cer:.2%}")
        console.print(f"  Alignment pass: {sr.alignment_result.alignment_pass}")


if __name__ == "__main__":
    cli()
