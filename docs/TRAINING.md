# Training

This page describes how the detectors of the DanceTrack system were trained (RF-DETR-2XL, RF-DETR-L, YOLO26X and D-FINE-L), then the networks and the decisions of the stages over the whole video. The weight files of the detectors and their digests are listed in [BOXES.md](BOXES.md) and in `holdtrack/resources/weights.json`. The training of the box corrector is described in [BOXES.md](BOXES.md), and that of the MOT17 system in [MOT17.md](MOT17.md).

## Data

| Set | Videos | Images |
|:--|:-:|:-:|
| DanceTrack training set | 40 | 41,796 |
| DanceTrack validation set | 25 | 25,508 |
| CrowdHuman, training and validation sets, full-body boxes | | 19,370 |

No detector is run on a video it was trained on. The test videos are read by detectors trained on DanceTrack videos outside the test set. The validation videos are read by detectors trained on the 40 training videos. The 32 training videos on which the system is measured are split in four folds of eight videos, and each fold is read by detectors trained on the 32 other training videos:

| Fold | Videos (`dancetrackNNNN`) |
|:-:|:--|
| 1 | 0002 0016 0029 0044 0053 0066 0075 0087 |
| 2 | 0006 0020 0032 0045 0055 0068 0080 0096 |
| 3 | 0008 0023 0033 0049 0057 0069 0082 0098 |
| 4 | 0012 0024 0037 0051 0061 0072 0083 0099 |

## RF-DETR-2XL

Training has two stages with the same settings. Both run at resolution 1120 with one scale, in batches of 16. The optimizer is AdamW with a learning rate of 1e-4 (1.5e-4 for the encoder), a weight decay of 1e-4, a layer decay of 0.8 and a component decay of 0.7. Gradients are clipped at 0.1. The model has 300 queries and 13 groups, and it trains in bfloat16 mixed precision with seed 20261107. The learning rate warms up over the first 5% of the updates, follows a cosine down to 1% at 95%, then stays constant. The weights kept are a moving average with a half-life of 1% of the stage, at its last update. The augmentations are those of RF-DETR. A frame is flipped horizontally with probability 0.5 and, with probability 0.5, resized to 400, 500 or 600 and then cropped to a size between 384 and 600. There is no mosaic and no mixup.

1. CrowdHuman, 10 epochs (12,100 updates), from the public checkpoint `rf-detr-xxlarge.pth`.
2. DanceTrack, 3 epochs, from the weights of stage 1, with a new optimizer and a new moving average:

| Videos read | Training videos | Updates |
|:--|:--|:-:|
| test set | the 40 training and 25 validation videos | 12,618 |
| validation set | the 40 training videos | 7,836 |
| fold 1 of the training set | the 32 other training videos | 5,952 |
| fold 2 | the 32 other training videos | 6,372 |
| fold 3 | the 32 other training videos | 6,297 |
| fold 4 | the 32 other training videos | 6,339 |

The mirrored frame, the frame at 1280, the vertical bands and the crops around each person are read with these same weights.

## RF-DETR-L

The weights that read the test and validation videos are trained in two stages, in batches of 16. The optimizer is AdamW with a constant learning rate of 2e-4 (3.2e-5 for the encoder), a weight decay of 1e-4, a layer decay of 0.8 and a component decay of 0.7. Gradients are clipped at 0.1, the model has 300 queries and 13 groups, and the moving average has a decay of 0.993. Training runs in bfloat16 mixed precision with seed 42 and the augmentations of RF-DETR-2XL, with one scale drawn per batch.

1. CrowdHuman, 10 epochs (12,100 updates), from the public checkpoint `rf-detr-large.pth`, at 1120 with scales 840 to 1400 by steps of 56.
2. The 40 DanceTrack training videos, 3 epochs (7,836 updates), from the weights of stage 1, at 1344 with scales 1064 to 1624 by steps of 56.

The weights that read the four folds of the training set are trained in one stage with `rfdetr` 1.2.1. Each starts from the public checkpoint `rf-detr-large.pth` and runs one epoch on the 32 other training videos (1,984, 2,124, 2,099 and 2,113 updates), at 1120 with scales 840 to 1400. The batch of 16 is accumulated one image at a time. The optimizer is AdamW with a constant learning rate of 1e-4 (1.5e-4 for the encoder) and a weight decay of 1e-4. The moving average has a decay of 0.993, and the seed is 20261027.

## YOLO26X

This detector is trained in one stage from the public checkpoint `yolo26x.pt`, on CrowdHuman and DanceTrack together. Each update reads one image of the CrowdHuman training set (15,000 images, full-body boxes) and one image of the 40 DanceTrack training videos. Training lasts 41,796 updates, one pass over the DanceTrack images. Frames are letterboxed at resolution 1280. The optimizer is AdamW with a learning rate of 1e-5 and a weight decay of 1e-4. The loss gains are 7.5 for boxes, 0.5 for classes and 1.5 for the distribution focal loss, and the one-to-many and one-to-one branches are weighted 0.8 and 0.2. Frames are flipped horizontally on every other update, with no mosaic, no mixup and no color jitter. The ignored regions of CrowdHuman are masked in the background loss, and the seed is 20261004. The weights kept are the moving average at the last update, and they read the frame and the mirrored frame.

These weights read the test and validation videos. Each fold of the training set is read by weights trained the same way on CrowdHuman and the 32 other training videos, with one pass over their images, which takes 31,752, 33,994, 33,593 and 33,812 updates.

## D-FINE-L

This detector is trained in one stage with the D-FINE source at commit `956d1709314c2c6a4df6f34de232054578a7449f`, from the public checkpoint `dfine_l_obj2coco.pth` (Objects365 then COCO), without a CrowdHuman stage. The head keeps its 80 classes, and persons are COCO category 1. Training reads one frame out of four of each video (frames 1, 5, 9, and so on) for 24 epochs. The resolution is 640, with the scales of the D-FINE collate function, from 480 to 800 by steps of 32, and batches hold 8 images. The optimizer is AdamW with a constant learning rate of 2.5e-4 (1.25e-5 for the backbone), without warm-up. The weight decay is 1.25e-4, with none on the normalization layers of the encoder and decoder. Gradients are clipped at 0.1, training runs in mixed precision, the moving average has a decay of 0.9999 and the seed is 20261016. The augmentations are those of D-FINE, a photometric distortion with probability 0.5, a zoom out, an IoU crop with probability 0.8 and a horizontal flip. The weights kept are the moving average after the last epoch.

| Videos read | Training videos | Images | Updates |
|:--|:--|:-:|:-:|
| test and validation sets | the 32 training videos of the four folds | 8,517 | 25,536 |
| fold 1 of the training set | the 32 other training videos | 7,947 | 23,832 |
| fold 2 | the 32 other training videos | 8,507 | 25,512 |
| fold 3 | the 32 other training videos | 8,407 | 25,200 |
| fold 4 | the 32 other training videos | 8,462 | 25,368 |

## The portraits

Two networks compare the portraits of the stages over the whole video ([WHOLE_VIDEO.md](WHOLE_VIDEO.md)), one for the upper body and one for the legs.

```bash
python -m holdtrack.whole_video.networks upper_body videos/* --out weights/whole_video/upper_body.pt
python -m holdtrack.whole_video.networks legs videos/* --out weights/whole_video/legs.pt
```

They learn one question: these persons were seen before, the same ones are seen now, who is who? Only persons of the same video are compared. Each network is a small attention head on frozen DINOv2 features. It is trained for 3,000 updates with AdamW, a learning rate of 1.5e-3 and a weight decay of 0.02. Gradients are clipped at 1. A batch holds up to 144 portraits of the upper body, or 96 of the legs, each with 224 cells drawn at random, and 320 cells are read at inference. The training videos are the 57 annotated videos and eight other training videos of DanceTrack (0001, 0015, 0027, 0039, 0052, 0062, 0074 and 0086), whose tracks are those of the annotation.

## The faces

```bash
python -m holdtrack.whole_video.networks faces videos/* --out weights/whole_video/faces.pt
```

fine-tunes the public AdaFace IR-101 on the same question. Its first 16 blocks are frozen, and the statistics of the batch normalization stay those of the public network. The training runs 800 updates of AdamW at a learning rate of 3e-5, with a warm-up of 60 updates and a cosine down to 0. A batch holds four videos, eight persons per video, three windows of 48 frames per person and three faces per window. A term of weight 0.02 pulls the weights towards the public ones.

## The decisions over the whole video

```bash
python -m holdtrack.whole_video.learn videos/* --out models --sapiensid sapiensid/tasks/sapiensID/src
```

learns, one after the other, the successions, the weights of the score, the decision frame by frame, the value of a missed box and the names of the detections that no track uses. The weights of the score are learned by ranking: the true assignment must score above each assignment that is one change away from it. On the 57 annotated videos, the successions, the weights and the missed persons are learned in eight groups of videos and applied to the group left out. The two portrait networks, the face network and the decision frame by frame use four groups, each made of two of the eight. The training video dancetrack0008 has errors in its annotated identities and is left out, except for the successions. The released curves of the votes, five numbers for each kind of portrait, and their steepness are fitted on the 57 videos together.

[`whole_video_training.py`](../research/replays/whole_video_training.py) runs this training on the stored outputs of the 57 videos.
