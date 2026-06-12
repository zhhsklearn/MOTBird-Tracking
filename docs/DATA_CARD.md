# Dataset Access and Public Subset Plan

## Dataset summary

The manuscript describes a natural-scene bird MOT dataset with:

- 2301 sequences,
- 617,946 frames,
- 892,057 annotated boxes,
- 5095 trajectories.

The TrackEval test protocol uses 184,543 valid GT detections after MOTChallenge-style conversion.

## Recommended public-release levels

### Level 1: Fully public code

Release source code, configuration files, evaluation scripts and result tables. This is the minimum needed for reviewer inspection.

### Level 2: Authorized sample subset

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

### Level 3: Full benchmark or evaluation server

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

## Ethics and privacy

The dataset should include a short statement that videos were collected or reused under non-invasive conditions, with no animal capture, handling or experimental manipulation. Any location-sensitive or source-restricted video material should be excluded from the public subset.

