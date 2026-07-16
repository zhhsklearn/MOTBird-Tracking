# Dataset Card and Access Status

## Dataset summary

The manuscript describes a natural-scene bird MOT dataset with:

- 2301 sequences,
- 617,946 frames,
- 892,057 annotated boxes,
- 5095 trajectories.

The dataset represents 6.16 hours of video. The TrackEval test protocol uses 184,543 valid GT detections after MOTChallenge-style conversion.

The videos were supplied by Huai'an Zoo in Huai'an, Jiangsu, China, with authorization for the research. The exact capture period must be confirmed against the zoo's source records before archival publication; file-system and embedded media timestamps are not treated as reliable capture dates.

## Current release level

The public repository currently releases code, configurations, evaluation scripts, and aggregate result tables. It does not redistribute zoo video or annotations.

## Planned authorized sample subset

Release a small sample with the same structure as the full benchmark:

```text
BFT_sample/
  test/
    Sequence001/
      img1/
      gt/gt.txt
      seqinfo.ini
  seqmaps/
```

The sample should include diverse cases such as dense interaction, occlusion, resting groups and feeding scenes.

## Full benchmark or evaluation server

If source-video restrictions prevent public download, provide one of the following:

- request-based access through the corresponding author,
- an online evaluation server,
- detector dumps and prediction files sufficient to reproduce the paper tables.

## Required metadata

For each sequence, include:

- sequence name,
- frame rate,
- frame size,
- number of frames,
- annotation format,
- allowed use and redistribution terms.

## Annotation format

Use MOTChallenge-style rows:

```text
frame,id,x,y,width,height,confidence,class,visibility
```

All currently converted annotations have confidence, class, and visibility values equal to 1. Therefore, a true manually annotated occlusion rate cannot be derived from the released MOT columns.

## Split and conversion audit

- The training, validation, and test lists contain no repeated sequence names.
- The current metadata proves sequence-level separation only. Camera, recording-session, and source-long-video group identifiers were not preserved, so isolation at those levels cannot be claimed.
- `train_stage2` and `val` were stratified by behavior class with random seed 42. The original train/test split was random at the sequence level.
- The test annotations contain 184,846 raw rows. TrackEval conversion removes 303 repeated `(frame, track_id)` rows, leaving 184,543 rows. No size, visibility, or class filter is responsible for these removals.

## Ethics and privacy

The videos document routine zoo-housed bird behavior. The tracking study did not involve capture, handling, or experimental manipulation. Any future public subset must be approved separately by the zoo and screened for location-sensitive or restricted material.
