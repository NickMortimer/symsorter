"""
Command-line interface for SymSorter
"""
import typer
from pathlib import Path
from typing import List, Optional
import sys
import json

app = typer.Typer(
    name="symsorter",
    help="SymSorter - A CLIP-based image classification and similarity tool",
    no_args_is_help=True,
    # Locals in a traceback can hold file content (e.g. a sealed survey's row
    # from a mixed table), so they are never shown.
    pretty_exceptions_show_locals=False,
)

# Import the encode and inspect commands directly from clip_encode
from .clip_encode import doit_encode as encode, inspect

# Register the commands with the main app
app.command(name="encode")(encode)
app.command(name="inspect")(inspect)

# New: merge per-folder classifications.json into one COCO JSON
@app.command(name="merge-coco")
def merge_coco(
    root: Path = typer.Argument(..., help="Root directory to scan for classifications.json"),
    out: Path = typer.Option(Path("merged_classifications.json"), "--out", "-o", help="Output COCO JSON path"),
    exclude_hidden: bool = typer.Option(False, "--exclude-hidden", help="Exclude images marked hidden=True"),
):
    """
    Merge all classifications.json under ROOT into a single COCO JSON.
    """
    try:
        from .io.aggregate import find_classification_manifests, merge_coco_manifests
        from .io.classifications import ensure_json_serializable
    except Exception as e:
        typer.echo(f"❌ Missing dependencies or modules: {e}", err=True)
        raise typer.Exit(1)

    manifests = find_classification_manifests(root)
    if not manifests:
        typer.echo(f"❌ No classifications.json found under {root}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Found {len(manifests)} manifests")
    merged = merge_coco_manifests(root, manifests, include_hidden=not exclude_hidden)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(ensure_json_serializable(merged), f, indent=2, ensure_ascii=False)
    typer.echo(f"✅ Wrote merged COCO to {out}")

@app.command()
def gui(
    embeddings_file: Path = typer.Option(None, help="NPZ file with CLIP embeddings to load"),
    class_file: Path = typer.Option(None, help="Text file with class names (one per line)"),
    survey_root: List[Path] = typer.Option(
        None,
        "--survey-root",
        help="Survey root used to locate original frames (repeatable; replaces saved roots)",
    ),
):
    """
    Launch the SymSorter GUI for image classification and sorting.
    """
    try:
        from PySide6.QtWidgets import QApplication
        from .image_browser import ImageBrowser
        
        # Create QApplication
        if not QApplication.instance():
            app_qt = QApplication(sys.argv)
        else:
            app_qt = QApplication.instance()

        if survey_root:
            from .ui.frame_settings import (
                FrameSettings,
                load_frame_settings,
                save_frame_settings,
            )

            current = load_frame_settings()
            save_frame_settings(
                FrameSettings(
                    survey_roots=list(survey_root),
                    roi_csv=current.roi_csv,
                )
            )
        
        # Create and show the image browser
        browser = ImageBrowser(class_file=str(class_file) if class_file else None)
        
        # Load embeddings if provided
        if embeddings_file and embeddings_file.exists():
            browser.load_folder_from_path(str(embeddings_file))
        
        browser.show()
        
        # Run the application
        sys.exit(app_qt.exec())
        
    except ImportError as e:
        typer.echo("❌ GUI dependencies not available. Install with:", err=True)
        typer.echo("pip install 'symsorter[gui]'", err=True)
        raise typer.Exit(1)
    except Exception as e:
        typer.echo(f"❌ Error launching GUI: {e}", err=True)
        raise typer.Exit(1)

@app.command()
def similarity(
    embeddings_file: Path = typer.Argument(..., help="NPZ file with CLIP embeddings"),
    query_image: Path = typer.Argument(..., help="Query image to find similar images for"),
    top_k: int = typer.Option(10, help="Number of most similar images to return"),
    output_dir: Path = typer.Option(None, help="Directory to copy similar images to")
):
    """
    Find images most similar to a query image using CLIP embeddings.
    """
    import numpy as np
    import shutil
    from .clip_encode import load_existing_embeddings, load_clip_model, CLIP_AVAILABLE
    
    if not CLIP_AVAILABLE:
        typer.echo("❌ CLIP not installed. Install with: pip install open-clip-torch", err=True)
        raise typer.Exit(1)
    
    try:
        # Load embeddings
        embeddings, _, _ = load_existing_embeddings(embeddings_file)
        if not embeddings:
            typer.echo(f"❌ No embeddings found in {embeddings_file}")
            raise typer.Exit(1)
        
        # Load CLIP model
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = load_clip_model(device)
        
        # Process query image
        from PIL import Image
        query_img = Image.open(query_image).convert("RGB")
        query_tensor = preprocess(query_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            query_features = model.encode_image(query_tensor)
            query_features /= query_features.norm(dim=-1, keepdim=True)
        
        query_embedding = query_features.cpu().numpy().flatten()
        
        # Calculate similarities
        similarities = []
        for filename, embedding in embeddings.items():
            similarity = np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
            )
            similarities.append((filename, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Display results
        typer.echo(f"🔍 Top {top_k} most similar images to {query_image.name}:")
        typer.echo()
        
        image_dir = embeddings_file.parent
        for i, (filename, sim) in enumerate(similarities[:top_k], 1):
            typer.echo(f"{i:2d}. {filename:<30} (similarity: {sim:.4f})")
            
            # Copy to output directory if specified
            if output_dir:
                output_dir.mkdir(exist_ok=True)
                src = image_dir / filename
                dst = output_dir / f"{i:02d}_{filename}"
                if src.exists():
                    shutil.copy2(src, dst)
        
        if output_dir:
            typer.echo(f"\n📁 Similar images copied to {output_dir}")
        
    except Exception as e:
        typer.echo(f"❌ Error: {e}", err=True)
        raise typer.Exit(1)
    
from .commands.sort_images import sort_images_command
from .commands.prepare_dataset import (
    prepare_dataset_command,
    update_json_from_symsorter_command,
)
from .commands.outline_draft import outline_draft_command
from .commands.outline_import_boxes import outline_import_boxes_command
from .commands.outline_export_frames import outline_export_frames_command
from .commands.outline_export_contract import outline_export_contract_command
from .commands.marks import (
    marks_check_command, marks_import_command, marks_match_command)
from .commands.marks_queue import marks_queue_command
from .commands.marks_pose import marks_locate_command, marks_pose_command
from .commands.outline_sam_drafts import outline_sam_drafts_command
from .commands.outline_merge_drafts import outline_merge_drafts_command
from .outline.backends import DEFAULT_SAM_MODEL
from .commands.remap_sorted_npz import remap_sorted_npz_command

@app.command(name="sort")
def sort(
    root: Path = typer.Argument(..., help="Root directory to scan for classifications.json"),
    out: Path = typer.Argument(..., help="Output root directory"), 
    shard_size: int = typer.Option(5000, "--shard-size", "-n", help="Max images per shard subdirectory"),
    exclude_hidden: bool = typer.Option(False, "--exclude-hidden", help="Exclude images marked hidden=True"),
    link: bool = typer.Option(False, "--link", help="Use symlinks instead of copying files"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print actions without writing files"),
):
    """Sort and shard images by classification into an output directory."""
    return sort_images_command(
        root=root,
        out=out,
        shard_size=shard_size,
        exclude_hidden=exclude_hidden,
        link=link,
        dry_run=dry_run,
    )    


@app.command(name="prepare")
def prepare(
    root: Path = typer.Argument(..., help="Root directory containing images and Labelme/X-AnyLabeling JSON files"),
    out: Path = typer.Option(None, "--out", "-o", help="Output thumbnail directory (default: <root>/symsorter_prepared)"),
    thumb_size: int = typer.Option(224, "--thumb-size", help="Thumbnail size in pixels"),
    context_scale: float = typer.Option(1.6, "--context-scale", help="ROI context scale around annotation"),
):
    """Create ROI-centered thumbnails for sorting in SymSorter."""
    out_dir = out or (root / "symsorter_prepared")
    prepare_dataset_command(
        root=root,
        out_dir=out_dir,
        thumb_size=thumb_size,
        context_scale=context_scale,
    )


@app.command(name="update-json")
def update_json(
    prepared_dir: Path = typer.Argument(..., help="Directory created by prepare containing thumbnails and mapping file"),
    source_root: Path = typer.Option(None, "--source-root", help="Original dataset root (optional; inferred from mapping if omitted)"),
    replace_label: bool = typer.Option(False, "--replace-label", help="Replace original shape label with SymSorter class name"),
):
    """Write SymSorter classification results back into source JSON files."""
    update_json_from_symsorter_command(
        prepared_dir=prepared_dir,
        source_root=source_root,
        replace_label=replace_label,
    )


@app.command(name="outline-draft")
def outline_draft(
    thumbs: Path = typer.Option(
        ...,
        "--thumbs",
        help="Root of sorted shards (…/sorted or a single class folder)",
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Optional directory for manifest.jsonl (LabelMe JSON is written beside each thumb)",
    ),
    classes: str = typer.Option(
        "turtle-surface,turtle-deep",
        "--classes",
        help="Comma-separated class folder names to include",
    ),
    backend: str = typer.Option(
        "sam",
        "--backend",
        help="Draft backend: sam (Ultralytics SAM, default), box, or threshold",
    ),
    sam_model: str = typer.Option(
        "sam_b.pt",
        "--sam-model",
        help="Ultralytics SAM weights (used when --backend sam)",
    ),
    device: str = typer.Option(
        None,
        "--device",
        help="Torch device for SAM (e.g. cpu, mps, cuda:0); default is Ultralytics auto",
    ),
    limit: int = typer.Option(
        None,
        "--limit",
        help="Process only the first N thumbs (smoke runs)",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace existing LabelMe JSON beside thumbs (skips by default)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Enumerate only; print counts; write nothing",
    ),
):
    """Generate draft turtle polygons beside sorted 224×224 thumbs (no yolo_finds)."""
    return outline_draft_command(
        thumbs=thumbs,
        out=out,
        classes=classes,
        backend=backend,
        limit=limit,
        overwrite=overwrite,
        dry_run=dry_run,
        sam_model=sam_model,
        device=device,
    )


@app.command(name="outline-import-boxes")
def outline_import_boxes(
    thumbs: Path = typer.Option(
        ...,
        "--thumbs",
        help="Root of sorted shards (…/sorted or a single class folder)",
    ),
    yolo_finds: Path = typer.Option(
        ...,
        "--yolo-finds",
        help="yolo_finds root with {FLIGHT}/images and/or slices",
    ),
    metadata_root: Path = typer.Option(
        None,
        "--metadata-root",
        help="Optional root of *_crops_metadata.csv (Timor2 turtle_v01_run02)",
    ),
    classes: str = typer.Option(
        "turtle-surface,turtle-deep",
        "--classes",
        help="Comma-separated class folder names to include",
    ),
    limit: int = typer.Option(
        None,
        "--limit",
        help="Process only the first N thumbs (smoke runs)",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace existing turtle_box rectangles beside thumbs",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Match only; write nothing",
    ),
    run_sam: bool = typer.Option(
        False,
        "--sam/--no-sam",
        help="After importing boxes, run SAM on each box (turtledrone segment.py pattern)",
    ),
    sam_model: str = typer.Option(
        "sam_b.pt",
        "--sam-model",
        help="Ultralytics SAM weights when --sam is set",
    ),
    device: str = typer.Option(
        None,
        "--device",
        help="Torch device for SAM (cpu, mps, cuda:0)",
    ),
    min_match_score: float = typer.Option(
        0.5,
        "--min-match-score",
        help="Minimum cv2.matchTemplate score when metadata is unavailable",
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Optional directory for import_boxes_manifest.jsonl",
    ),
):
    """Copy YOLO/slice boxes onto sorted 224 thumbs (for SAM prompts)."""
    return outline_import_boxes_command(
        thumbs=thumbs,
        yolo_finds=yolo_finds,
        metadata_root=metadata_root,
        classes=classes,
        limit=limit,
        overwrite=overwrite,
        dry_run=dry_run,
        run_sam=run_sam,
        sam_model=sam_model,
        device=device,
        min_match_score=min_match_score,
        out=out,
    )


@app.command(name="outline-export-frames")
def outline_export_frames(
    thumbs: list[Path] = typer.Option(
        ...,
        "--thumbs",
        help="Thumbnail folder of flat *_224px.jpg files (repeatable)",
    ),
    survey_roots: list[Path] = typer.Option(
        ...,
        "--survey-root",
        help="Root used to locate original frames (repeatable)",
    ),
    roi_csv: Path = typer.Option(
        ...,
        "--roi-csv",
        help="thumb_roi.csv; only status=ok rows are used",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Output directory for frame links, LabelMe JSON, and manifest",
    ),
    link: str = typer.Option(
        "hard",
        "--link",
        help="Place frames by hardlink, symlink, or copy (hard|sym|copy)",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Rebuild a frame JSON that already exists",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Count only; write nothing",
    ),
    limit: int = typer.Option(
        None,
        "--limit",
        help="Process only the first N thumbs",
    ),
):
    """Write locked thumb outlines onto original frames."""
    return outline_export_frames_command(
        thumbs=thumbs,
        survey_roots=survey_roots,
        roi_csv=roi_csv,
        out=out,
        link=link,
        overwrite=overwrite,
        dry_run=dry_run,
        limit=limit,
    )


@app.command(name="outline-export-contract")
def outline_export_contract(
    thumbs: list[Path] = typer.Option(..., "--thumbs", help="Thumbnail folder of flat *_224px.jpg files (repeatable)"),
    roi_csv: Path = typer.Option(..., "--roi-csv", help="thumb_roi.csv; only status=ok rows are used"),
    survey_roots: list[Path] = typer.Option(..., "--survey-root", help="Root used to locate original frames (repeatable)"),
    denylist: Path = typer.Option(..., "--denylist", help="Sealed survey ids, one per line"),
    out: Path = typer.Option(..., "--out", help="outlines.jsonl to write (overwritten)"),
):
    """Write locked thumb outlines as outlines.jsonl in full-frame pixels, excluding sealed surveys."""
    return outline_export_contract_command(
        thumbs=thumbs, roi_csv=roi_csv, survey_roots=survey_roots, denylist=denylist, out=out
    )


@app.command(name="outline-sam-drafts")
def outline_sam_drafts(
    thumbs: list[Path] = typer.Option(..., "--thumbs", help="Thumbnail folder of flat *_224px.jpg files (repeatable)"),
    roi_csv: Path = typer.Option(..., "--roi-csv", help="thumb_roi.csv; only status=ok rows are used"),
    denylist: Path = typer.Option(..., "--denylist", help="Sealed survey ids, one per line"),
    dropped: Optional[Path] = typer.Option(None, "--dropped", help="Dropped survey ids, one per line"),
    frames_list: Path = typer.Option(..., "--frames-list", help="Text/.gz list of full-size frame paths"),
    out: Path = typer.Option(..., "--out", help="Zip of LabelMe drafts to write (overwritten)"),
    sam_model: str = typer.Option(DEFAULT_SAM_MODEL, "--sam-model", help="Ultralytics SAM weights"),
    device: Optional[str] = typer.Option(None, "--device", help="Torch device, e.g. cuda:0"),
    limit: Optional[int] = typer.Option(None, "--limit", help="Only consider the first N thumbs"),
    redo_drafts: bool = typer.Option(False, "--redo-drafts", help="Replace only untouched SAM drafts (never locked or edited outlines)"),
    check_window: bool = typer.Option(False, "--check-window", help="Also decode each frame to confirm the thumb is its crop (slow on the USB RAID)"),
):
    """Draft turtle outlines with SAM from the original ROI boxes, into a zip (thumb folders untouched)."""
    rc = outline_sam_drafts_command(
        thumbs=thumbs, roi_csv=roi_csv, denylist=denylist, dropped=dropped,
        frames_list=frames_list, out=out, sam_model=sam_model, device=device,
        limit=limit, redo_drafts=redo_drafts, check_window=check_window,
    )
    if rc:
        raise typer.Exit(rc)


@app.command(name="outline-merge-drafts")
def outline_merge_drafts(
    zip_path: Path = typer.Option(..., "--zip", help="Zip (or unzipped folder) from outline-sam-drafts"),
    thumbs: list[Path] = typer.Option(..., "--thumbs", help="Thumbnail folder to merge into (repeatable; names must match the zip folders)"),
    redo_drafts: bool = typer.Option(False, "--redo-drafts", help="Replace only untouched SAM drafts (never locked or edited outlines)"),
):
    """Add SAM drafts to thumbs that are still unoutlined; never overwrites existing or locked outlines."""
    return outline_merge_drafts_command(zip_path=zip_path, thumbs=thumbs, redo_drafts=redo_drafts)


@app.command(name="review-golden-shortlist")
def review_golden_shortlist(
    thumb_roi: Path = typer.Option(..., "--thumb-roi", help="thumb_roi.csv"),
    out: Path = typer.Option(..., "--out", help="Shortlist folder to write"),
    split: Path = typer.Option(Path("~/proj/slices/split.json").expanduser(), "--split", help="split.json"),
    sealed: Path = typer.Option(Path("~/proj/slices/sealed_surveys.txt").expanduser(), "--sealed", help="Sealed survey ids"),
    survey_root: List[Path] = typer.Option([], "--survey-root", help="Survey root holding <flight>/images (repeatable)"),
    k: int = typer.Option(12, "--k", help="Number of clusters"),
    exclude_site: List[str] = typer.Option(["GRAV"], "--exclude-site", help="Site to exclude (repeatable)"),
):
    """Shortlist golden-library candidates from train-side thumbs.

Then, in the SymSorter grid, open OUT/grid.npz and load OUT/classes.yaml from the menu; mark the
golden picks (key 1), then run review-golden-finalise OUT."""
    from .review.encode import DinoEncoder
    from .review.golden import shortlist
    counts = shortlist(thumb_roi, split, sealed, list(survey_root), out, DinoEncoder(),
                       k=k, exclude_sites=tuple(exclude_site))
    typer.echo(json.dumps(counts))
    typer.echo(f"Next: open {out / 'grid.npz'} in the SymSorter grid, load {out / 'classes.yaml'} "
               f"from the menu, mark picks with key 1, then run: symsorter review-golden-finalise {out} --out-root DIR")


@app.command(name="review-golden-finalise")
def review_golden_finalise(
    shortlist_dir: Path = typer.Argument(..., help="Shortlist folder with classifications.json"),
    out_root: Path = typer.Option(..., "--out-root", help="Golden library root"),
    cls: str = typer.Option("turtle", "--class", help="Class name"),
):
    """Write the picked thumbs as the next golden library version."""
    from .review.golden import finalise
    typer.echo(str(finalise(shortlist_dir, out_root, cls)))


@app.command(name="review-build")
def review_build(
    dets: Path = typer.Argument(..., help="Detections JSONL (one line per frame: frame, dets)"),
    flight: str = typer.Option(..., "--flight", help="Flight name"),
    out: Path = typer.Option(..., "--out", help="Output folder"),
    survey_id: Optional[str] = typer.Option(None, "--survey-id", help="Survey id (default: flight)"),
    floor: float = typer.Option(0.2, "--floor", help="Score floor"),
    sealed: Path = typer.Option(Path("~/proj/slices/sealed_surveys.txt").expanduser(), "--sealed", help="Sealed survey ids"),
    extras: Optional[Path] = typer.Option(None, "--extras", help="Extra boxes JSONL (frame, box, source)"),
    detector: str = typer.Option("", "--detector", help="Detector name"),
    weights: str = typer.Option("", "--weights", help="Detector weights path"),
    new_version: bool = typer.Option(False, "--new-version", help="Archive existing reviewed output to old_v<N>"),
    survey_root: List[Path] = typer.Option([], "--survey-root", help="Survey root to find frames in by stem, folders named for the flight only (repeatable)"),
    pose: Optional[Path] = typer.Option(None, "--pose", help="Pose CSV: fills ground position, line, frame index and groups"),
    gate: float = typer.Option(4.0, "--gate", help="Grouping gate in metres (with --pose)"),
    max_gap: int = typer.Option(1, "--max-gap", help="Photos a sighting may skip and still link (with --pose)"),
):
    """Build review candidates and embeddings for one flight."""
    from .review.build import build_flight
    from .review.encode import DinoEncoder
    try:
        c = build_flight(dets, out, flight, DinoEncoder(), sealed=sealed, survey_id=survey_id,
                         floor=floor, detector=detector, weights=weights, extras=extras,
                         new_version=new_version, survey_roots=list(survey_root),
                         pose=pose, gate=gate, max_gap=max_gap)
    except (ValueError, FileExistsError) as exc:
        typer.echo(f"review-build: {exc}", err=True)
        raise typer.Exit(1)
    frames = len({i.frame_stem for i in c.items})
    typer.echo(f"{len(c.items)} candidates in {frames} frames")
    typer.echo(f"{out / 'candidates.json'}\n{out / 'embeddings.npz'}")


@app.command(name="review-export-thumbs")
def review_export_thumbs(
    flight: Path = typer.Argument(
        ..., help="Flight folder with candidates.json and embeddings.npz"
    ),
    survey_root: List[Path] = typer.Option(
        ...,
        "--survey-root",
        help="Survey root to find frames in by stem, folders named for the flight only (repeatable)",
    ),
):
    """Write context-crop thumbs so the grid can open this flight."""
    from .outline.frames import FrameResolver
    from .review.contract import ContractError, load_candidates
    from .review.export_thumbs import export_thumbs

    flight = Path(flight)
    try:
        cands = load_candidates(flight / "candidates.json")
        resolver = FrameResolver(list(survey_root), strict=True)

        def frame_path(cand):
            return resolver.find(cands.flight, cand.frame_stem)

        written = export_thumbs(flight, frame_path)
    except (ContractError, OSError) as exc:
        typer.echo(f"review-export-thumbs: {exc}", err=True)
        raise typer.Exit(1)
    skipped = len(cands.items) - written
    typer.echo(f"{written} thumbs")
    if skipped:
        typer.echo(f"{skipped} candidates skipped (frame not found)")
    typer.echo(str(flight / "thumbs"))
    typer.echo(
        "Labels made in the grid on this export are saved to "
        "thumbs/classifications.json and are not yet written to the "
        "flight's audit.jsonl."
    )


reviewer_app = typer.Typer(help="Permanent reviewer ids. Names stay in the registry.")
app.add_typer(reviewer_app, name="reviewer")


def _registry_path(path: Optional[Path]):
    from .blind.reviewers import DEFAULT_REGISTRY
    return DEFAULT_REGISTRY if path is None else path


@reviewer_app.command("add")
def reviewer_add(
    name: str = typer.Argument(..., help="Name kept in the registry"),
    registry: Optional[Path] = typer.Option(None, "--registry", help="Registry jsonl"),
):
    """Issue a permanent reviewer id and print it."""
    from .blind.reviewers import add_reviewer
    typer.echo(add_reviewer(_registry_path(registry), name))


@reviewer_app.command("list")
def reviewer_list(
    registry: Optional[Path] = typer.Option(None, "--registry", help="Registry jsonl"),
):
    """Print id and name, one reviewer per line."""
    from .blind.reviewers import load_registry
    for rid, person in load_registry(_registry_path(registry)).items():
        typer.echo(f"{rid}\t{person}")


@reviewer_app.command("rename")
def reviewer_rename(
    rid: str = typer.Argument(..., help="Reviewer id"),
    name: str = typer.Argument(..., help="New name"),
    registry: Optional[Path] = typer.Option(None, "--registry", help="Registry jsonl"),
):
    """Append a new name for an existing id. The last line wins."""
    from .blind.reviewers import rename_reviewer
    try:
        rename_reviewer(_registry_path(registry), rid, name)
    except KeyError:
        typer.echo(f"unknown reviewer id: {rid}", err=True)
        raise typer.Exit(1)


def _echo_blind(report: dict) -> None:
    """Counts and the effort table. No survey names, paths or frame names."""
    typer.echo(f"surveys_used {report['surveys_used']}")
    typer.echo(f"surveys_excluded {report['surveys_excluded']}")
    typer.echo(f"surveys_refused {report['surveys_refused']}")
    strata = report["strata"]
    typer.echo(f"strata M {strata['M']} N {strata['N']} R {strata['R']}")
    typer.echo(f"excluded_land {report['excluded_land']}")
    typer.echo(f"uncovered {report['uncovered']}")
    typer.echo(f"animals {report['animals']}")
    typer.echo(f"animals_split {report['animals_split']}")
    typer.echo(f"frames_without_labelme {report['frames_without_labelme']}")
    typer.echo(f"frames_without_pose {report['frames_without_pose']}")
    source = report["pose_source"]
    typer.echo(f"pose_dewarp {source['dewarp']} pose_nominal {source['nominal']}")
    if report.get("took_all"):
        typer.echo("budget exceeds population; every eligible cell taken")
    effort = report["effort"]
    typer.echo(f"slice_reviews {effort['slice_reviews']}")
    typer.echo(f"unique {effort['unique']}")
    typer.echo(f"doubles {effort['doubles']}")
    for row in effort["per_reviewer"]:
        typer.echo(
            f"reviewer {row['reviewer_id']}: {row['slices']} slices, "
            f"{row['hours_20s']:.2f} h at 20 s, {row['hours_30s']:.2f} h at 30 s"
        )


@app.command(name="blind-slices")
def blind_slices(
    surveys: Path = typer.Option(..., "--surveys", help="Survey list: lines country/site/flight, # comments"),
    survey_root: List[Path] = typer.Option(..., "--survey-root", help="Survey root (repeatable); first that contains the survey wins"),
    dets_dir: Path = typer.Option(..., "--dets-dir", help="Directory of <flight>.jsonl dets plus manifest.json"),
    golden_root: Path = typer.Option(..., "--golden-root", help="Golden library root (reject kinds for land exclusion)"),
    out: Path = typer.Option(..., "--out", help="New output directory; must not already exist"),
    budget: int = typer.Option(1900, "--budget", help="Unique slices to draw"),
    shares: str = typer.Option("0.25,0.25,0.50", "--shares", help="M,N,R stratum shares"),
    lam: float = typer.Option(0.3, "--lam", help="Defensive uniform share in the weights"),
    eps: float = typer.Option(0.01, "--eps", help="Score floor so every inclusion probability is positive"),
    reviewers: str = typer.Option("a,b,c,d", "--reviewers", help="Comma-separated reviewer ids"),
    registry: Optional[Path] = typer.Option(None, "--registry", help="Reviewer registry jsonl"),
    double: float = typer.Option(0.25, "--double", help="Fraction of slices given to two reviewers"),
    exclude: List[str] = typer.Option(["*/GRAV/*"], "--exclude", help="Glob matched against the survey line (repeatable)"),
    height_offsets: Optional[Path] = typer.Option(None, "--height-offsets", help="CSV survey,offset; overrides the fitted height"),
    gpg_recipient: str = typer.Option(..., "--gpg-recipient", help="gpg key id; the frame map is encrypted to this key"),
    predictor_card: Path = typer.Option(..., "--predictor-card", help="Frozen model.json; dets manifest weights must match"),
    device: Optional[str] = typer.Option(None, "--device", help="Torch device for the exclusion encoder"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count cells per stratum and what --budget would take; write nothing"),
    poses: str = typer.Option("csv", "--poses", help="csv: read poses from each survey's *_survey_area_data.csv, exiftool for frames it lacks; exif: exiftool for every frame"),
):
    """Draw a blind skill-review slice set.

    Each reviewer folder has only project.json and JPEG slices (no EXIF, no
    survey names). The map from slice to frame is gpg-encrypted. Refuses to
    start unless the recipient exists and the dets manifest matches the
    predictor card, and refuses to write into an existing --out. The default
    --exclude drops every */GRAV/* survey line. Do not point this at a sealed
    survey; development runs use a synthetic survey or the unsealed LAKE survey.
    """
    from .blind.pipeline import BlindOptions, run
    opts = BlindOptions(
        surveys=surveys,
        survey_roots=tuple(survey_root),
        dets_dir=dets_dir,
        golden_root=golden_root,
        out=out,
        gpg_recipient=gpg_recipient,
        predictor_card=predictor_card,
        budget=budget,
        shares=shares,
        lam=lam,
        eps=eps,
        reviewers=reviewers,
        double=double,
        exclude=tuple(exclude),
        height_offsets=height_offsets,
        device=device,
        registry=_registry_path(registry),
        dry_run=dry_run,
        poses=poses,
    )
    try:
        report = run(opts)
        if dry_run:
            typer.echo(json.dumps(report, indent=2))
            return
    except Exception as exc:
        message = str(exc)
        if "/" in message or "\\" in message:
            typer.echo(f"blind-slices: {type(exc).__name__}", err=True)
        else:
            typer.echo(f"blind-slices: {type(exc).__name__}: {message}", err=True)
        raise typer.Exit(1)
    _echo_blind(report)


@app.command(name="adjudication-build")
def adjudication_build(
    set_dir: Path = typer.Option(..., "--set", help="Blind set directory (key.jsonl.gpg)"),
    reviews: List[Path] = typer.Option(..., "--reviews", help="Reviewer folder (repeatable)"),
    dets_dir: Path = typer.Option(..., "--dets-dir", help="Directory of <flight>.jsonl detections"),
    thr_floor: float = typer.Option(0.3, "--thr-floor", help="Detection score floor"),
    judge: str = typer.Option(..., "--judge", help="Registry id recorded on the adjudication"),
    out: Path = typer.Option(..., "--out", help="New adjudication directory; must not already exist"),
    gpg_recipient: str = typer.Option(..., "--gpg-recipient", help="gpg key id for the points key"),
    registry: Optional[Path] = typer.Option(None, "--registry", help="Reviewer registry jsonl"),
):
    """Build a source-blind adjudication folder. Prints counts only."""
    from .blind.adjudicate import build_adjudication
    from .blind.reviewers import check_ids
    try:
        check_ids(_registry_path(registry), [judge])
        report = build_adjudication(
            set_dir, list(reviews), dets_dir, thr_floor, judge, out, gpg_recipient,
        )
    except Exception as exc:
        message = str(exc)
        if "/" in message or "\\" in message:
            typer.echo(f"adjudication-build: {type(exc).__name__}", err=True)
        else:
            typer.echo(f"adjudication-build: {type(exc).__name__}: {message}", err=True)
        raise typer.Exit(1)
    typer.echo(f"points {report['points']}")
    typer.echo(f"disputed {report['disputed']}")
    typer.echo(f"control {report['control']}")
    typer.echo(f"slices_unreviewed {report['slices_unreviewed']}")
    for name, count in report["patterns"].items():
        typer.echo(f"pattern {name} {count}")


def _echo_blind_error(command: str, exc: BaseException) -> None:
    message = str(exc)
    if "/" in message or "\\" in message:
        typer.echo(f"{command}: {type(exc).__name__}", err=True)
    else:
        typer.echo(f"{command}: {type(exc).__name__}: {message}", err=True)


@app.command(name="adjudication-subset")
def adjudication_subset(
    adjudication: Path = typer.Option(..., "--adjudication", help="Parent adjudication directory"),
    set_dir: Path = typer.Option(..., "--set", help="Blind set directory (slice images)"),
    reviewer_dir: Path = typer.Option(..., "--reviewer-dir", help="Reviewer folder to draw a subset for"),
    n: int = typer.Option(25, "--n", help="How many disputed points to draw"),
    judge: str = typer.Option(..., "--judge", help="Registry id recorded on the subset"),
    out: Path = typer.Option(..., "--out", help="New adjudication directory; must not already exist"),
    gpg_recipient: str = typer.Option(..., "--gpg-recipient", help="gpg key id for the points key"),
    registry: Optional[Path] = typer.Option(None, "--registry", help="Reviewer registry jsonl"),
):
    """Draw a source-blind subset for one reviewer. Prints the point count only."""
    from .blind.adjudicate import build_subset
    from .blind.reviewers import check_ids
    try:
        check_ids(_registry_path(registry), [judge])
        project = build_subset(
            adjudication, set_dir, reviewer_dir, n, judge, out, gpg_recipient,
        )
    except Exception as exc:
        _echo_blind_error("adjudication-subset", exc)
        raise typer.Exit(1)
    typer.echo(f"points {len(project.points)}")


@app.command(name="adjudication-agreement")
def adjudication_agreement(
    adjudication: Path = typer.Option(..., "--adjudication", help="Nick's adjudication directory"),
    subset: List[Path] = typer.Option(..., "--subset", help="Reviewer subset directory (repeatable)"),
    gpg_recipient_home: Optional[Path] = typer.Option(
        None,
        "--gpg-recipient-home",
        help="GNUPGHOME used to decrypt points keys",
    ),
):
    """Compare subset answers with Nick. Prints counts and writes agreement.json."""
    import os
    from .blind.adjudicate import agreement_report
    previous = os.environ.get("GNUPGHOME")
    if gpg_recipient_home is not None:
        os.environ["GNUPGHOME"] = str(gpg_recipient_home)
    try:
        try:
            report = agreement_report(adjudication, list(subset))
        except Exception as exc:
            _echo_blind_error("adjudication-agreement", exc)
            raise typer.Exit(1)
    finally:
        if gpg_recipient_home is not None:
            if previous is None:
                os.environ.pop("GNUPGHOME", None)
            else:
                os.environ["GNUPGHOME"] = previous
    controls = report["controls"]
    typer.echo(
        f"controls animal {controls['animal']} total {controls['total']} "
        f"consistency {controls['consistency']}"
    )
    for block in report["subsets"]:
        typer.echo(
            f"judge {block['judge']} n {block['n']} "
            f"agreement {block['agreement']} pooled {block['turtle_pooled']} "
            f"deep {block['turtle_deep']} surface {block['turtle_surface']}"
        )
        for name, value in block["by_class"].items():
            typer.echo(f"class {name} {value}")


@app.command(name="review-simulate")
def review_simulate(
    flight_dir: Path = typer.Argument(..., help="Built flight folder (candidates.json, embeddings.npz)"),
    golden_root: Path = typer.Option(..., "--golden-root", help="Golden root (one folder per class)"),
    truth: Path = typer.Option(..., "--truth", help="JSON {candidate id: label}"),
    tiles: int = typer.Option(48, "--tiles", help="Tiles per screen"),
    label_map: List[str] = typer.Option(
        [], "--map", help="Rename a truth label to a reference label, TRUTH=LABEL (repeatable)"),
):
    """Perfect-reviewer dry run: print screens needed to find 50/80/95/100 % of turtle groups and sightings. Writes nothing."""
    import numpy as np
    from .review.contract import combined, load_candidates, load_embeddings
    from .review.engine import ReviewEngine
    from .review.references import (
        check_encoders, is_turtle, label_is_turtle, load_references, ref_specs,
    )
    from .review.simulate import simulate
    c = load_candidates(flight_dir / "candidates.json")
    ids, tight, context, enc = load_embeddings(flight_dir / "embeddings.npz")
    if ids != [i.id for i in c.items]:
        raise typer.BadParameter("embeddings.npz ids do not match candidates.json")
    refs, used = load_references(golden_root)
    if not refs:
        raise typer.BadParameter(f"no golden references under {golden_root}")
    try:
        check_encoders(c.encoder, enc, golden_root, used)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    renames = {}
    for m in label_map:
        k, sep, v = m.partition("=")
        if not sep:
            raise typer.BadParameter(f"--map expects TRUTH=LABEL, got {m!r}")
        renames[k] = v
    t = {i: renames.get(lb, lb) for i, lb in json.loads(Path(truth).read_text(encoding="utf-8")).items()}
    known = {r.label for r in refs}
    turtle_labels = {r.label for r in refs if is_turtle(r)}
    for lb in sorted({lb for lb in t.values() if label_is_turtle(lb, turtle_labels, known)}
                     - known):
        typer.echo(f"warning: truth label {lb!r} has no reference; its tiles are never stamped",
                   err=True)
    emb = combined(tight, context)
    scores = np.array([np.nan if i.score is None else i.score for i in c.items])
    specs = ref_specs(refs, emb, scores)
    ref_for_label = {}
    for r in refs:
        ref_for_label.setdefault(r.label, r.id)
    eng = ReviewEngine(ids, [i.score for i in c.items], emb, [i.group for i in c.items], specs,
                       tiles, (next((r for r in refs if is_turtle(r)), refs[0])).id)
    typer.echo(json.dumps(simulate(eng, t, ref_for_label, turtle_labels)))


@app.command(name="remap-npz")
def remap_npz(
    thumbs: Path = typer.Option(
        ...,
        "--thumbs",
        help="Sorted root (…/sorted), a class folder, or a single shard_* folder",
    ),
    source: Path = typer.Option(
        ...,
        "--source",
        help="Root of original crop trees containing encoding_*.npz (e.g. turtle_v01_run02)",
    ),
    npz_name: str = typer.Option(
        "encoding_dinov3_224.npz",
        "--npz-name",
        help="NPZ basename to read from source and write into each sorted shard",
    ),
    classes: str = typer.Option(
        "turtle-surface,turtle-deep",
        "--classes",
        help="Comma-separated class folders under --thumbs",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace existing NPZ files in sorted shards",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Index and report match counts; write nothing",
    ),
    limit_shards: int = typer.Option(
        None,
        "--limit-shards",
        help="Only process the first N shards (smoke runs)",
    ),
):
    """Rebuild per-shard NPZs in sorted/ by joining original crop embeddings on filename."""
    return remap_sorted_npz_command(
        thumbs=thumbs,
        source=source,
        npz_name=npz_name,
        classes=classes,
        overwrite=overwrite,
        dry_run=dry_run,
        limit_shards=limit_shards,
    )


@app.command(name="dropcam-export")
def dropcam_export(
    folder: Path = typer.Argument(..., help="Drop-camera image folder (with classifications.json)"),
    copy: bool = typer.Option(False, "--copy", help="Also copy the picked frames to best_frames/"),
):
    """Export Dropcam picks to dropcam_picks.csv (and optionally best_frames/)."""
    from .dropcam.export import export_picks
    from .dropcam.session import DropcamSession, NoClassifications, PicksFileError
    from .dropcam.sharpness import SharpnessCache

    try:
        session = DropcamSession.open(folder)
    except (NoClassifications, PicksFileError) as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    path, copied = export_picks(session, SharpnessCache.load(folder), copy_frames=copy)
    counts = {k: sum(session.status(i) == k for i in range(len(session.stations)))
              for k in ("done", "partial", "unreviewed")}
    typer.echo(f"Wrote {path}" + (f" and copied {copied} files to best_frames/" if copy else ""))
    typer.echo(f"Stations: done {counts['done']}, partial {counts['partial']}, "
               f"unreviewed {counts['unreviewed']}")


def main():
    """Main entry point for symsorter CLI"""
    app()


def encode_command():
    """Entry point for the standalone ``symsorter-encode`` script (same as ``symsorter encode``)."""
    typer.run(encode)


@app.command(name="marks-check")
def marks_check(
    register: Path = typer.Argument(..., help="marks_register.jsonl to validate"),
    sealed: Path = typer.Option(..., "--sealed", help="Sealed survey names, one per line"),
):
    """Validate a marks register file and print its row and entry counts."""
    return marks_check_command(register=register, sealed=sealed)


@app.command(name="marks-import")
def marks_import(
    source: str = typer.Option(..., "--source", help="survey_mark, sorted_thumb or grid_label"),
    survey: Path = typer.Option(..., "--survey", help="Survey folder (its name is the flight)"),
    sealed: Path = typer.Option(..., "--sealed", help="Sealed survey names, one per line"),
    roi_csv: Optional[Path] = typer.Option(None, "--roi-csv", help="thumb_roi.csv (sorted_thumb only)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report only; append nothing"),
    no_survey_marks: bool = typer.Option(False, "--no-survey-marks", help="sorted_thumb only: this survey has no survey marks, so do not require them first"),
    labels: Optional[Path] = typer.Option(None, "--labels", help="The grid's saved classifications.json (grid_label only)"),
    queue: Optional[Path] = typer.Option(None, "--queue", help="Validation queue folder holding marks_queue.json (grid_label only)"),
    reviewer: Optional[str] = typer.Option(None, "--reviewer", help="Registered reviewer id R-XXXX (grid_label only)"),
    allow_unstamped: bool = typer.Option(False, "--allow-unstamped", help="grid_label only: accept a labels file with no reviewer id"),
):
    """Append the observer's marks or a reviewer's grid answers to the register (append-only).

    Survey marks are imported first, then sorted thumbnails; grid_label rows
    can follow at any time.
    """
    return marks_import_command(
        source=source, survey=survey, sealed=sealed, roi_csv=roi_csv,
        dry_run=dry_run, no_survey_marks=no_survey_marks,
        labels=labels, queue=queue, reviewer=reviewer,
        allow_unstamped=allow_unstamped)


@app.command(name="marks-match")
def marks_match(
    detections: Path = typer.Option(..., "--detections", help="Detections JSON lines: {frame, dets:[[x1,y1,x2,y2,score],...]}"),
    survey: Path = typer.Option(..., "--survey", help="Survey folder holding the register"),
    sealed: Path = typer.Option(..., "--sealed", help="Sealed survey names, one per line"),
    out: Path = typer.Option(..., "--out", help="Output folder (outside the survey)"),
):
    """Sort detections into known, new and missed against the register."""
    return marks_match_command(
        detections=detections, survey=survey, sealed=sealed, out=out)


@app.command(name="marks-queue")
def marks_queue(
    survey: Path = typer.Option(..., "--survey", help="Survey folder holding the register and the pictures"),
    sealed: Path = typer.Option(..., "--sealed", help="Sealed survey names, one per line"),
    reviewer: str = typer.Option(..., "--reviewer", help="Registered reviewer id (R-XXXX)"),
    out: Path = typer.Option(..., "--out", help="New folder for the thumbnails (outside the survey)"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Seed for the order and file names (repeatable runs)"),
):
    """Cut a blind review thumbnail for each entry the reviewer has not judged."""
    return marks_queue_command(
        survey=survey, sealed=sealed, reviewer=reviewer, out=out, seed=seed)


@app.command(name="marks-pose")
def marks_pose(
    survey: Path = typer.Option(..., "--survey", help="Survey folder holding the pictures (its name is the flight)"),
    sealed: Path = typer.Option(..., "--sealed", help="Sealed survey names, one per line"),
    height_offsets: Path = typer.Option(..., "--height-offsets", help="CSV with header flight,offset_m,method"),
    calibration_uncorrected: Optional[Path] = typer.Option(None, "--calibration-uncorrected", help="Calibration JSON for uncorrected photos (default: calibration_uncorrected.json in the survey folder, if any)"),
    calibration_corrected: Optional[Path] = typer.Option(None, "--calibration-corrected", help="Calibration JSON for corrected photos (default: calibration_corrected.json in the survey folder, if any)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report only; append nothing"),
    retire: bool = typer.Option(False, "--retire", help="Write retire rows for photos that had a pose and can no longer be posed (otherwise such a run is refused)"),
):
    """Append each photo's pose to marks_pose.jsonl beside the register (append-only)."""
    return marks_pose_command(
        survey=survey, sealed=sealed, height_offsets=height_offsets,
        calibration_uncorrected=calibration_uncorrected,
        calibration_corrected=calibration_corrected, dry_run=dry_run,
        retire=retire)


@app.command(name="marks-locate")
def marks_locate(
    survey: Path = typer.Option(..., "--survey", help="Survey folder holding the register and marks_pose.jsonl"),
    sealed: Path = typer.Option(..., "--sealed", help="Sealed survey names, one per line"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report only; append nothing"),
):
    """Append each entry's provisional ground position from the pose table (append-only; counts only)."""
    return marks_locate_command(survey=survey, sealed=sealed, dry_run=dry_run)


if __name__ == "__main__":
    main()
