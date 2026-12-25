# Identity over the whole video

The identity chain corrects one link, one box or one pair of identities at a time. An error that it misses lasts until the end of the video, or until another contact. The stages of [`holdtrack.whole_video`](../holdtrack/whole_video/) read the tracks of the chain again and decide with the whole video in view.

| Stage | Module | What it does |
|:--|:--|:--|
| Pieces | [`pieces`](../holdtrack/whole_video/pieces.py) | cuts each identity where the passes change object, or at an absence |
| Portraits | [`portraits`](../holdtrack/whole_video/portraits.py), [`cells`](../holdtrack/whole_video/cells.py), [`comparison`](../holdtrack/whole_video/comparison.py), [`faces`](../holdtrack/whole_video/faces.py) | chooses the clearest views of each piece and compares them two by two |
| Similarity | [`similarity`](../holdtrack/whole_video/similarity.py) | makes each similarity relative to the portraits taken around the same time |
| Successions | [`successions`](../holdtrack/whole_video/successions.py) | says how likely a piece is to follow another |
| Search | [`identities`](../holdtrack/whole_video/identities.py), [`search`](../holdtrack/whole_video/search.py) | gives each piece to a person |
| Frame by frame | [`contact`](../holdtrack/whole_video/contact.py), [`masks`](../holdtrack/whole_video/masks.py) | decides each box inside a contact |
| Missed persons | [`missed`](../holdtrack/whole_video/missed.py) | adds a box to a person who has none |
| Detections of nobody | [`unclaimed`](../holdtrack/whole_video/unclaimed.py), [`signatures`](../holdtrack/whole_video/signatures.py) | recognizes the persons that only the detectors see |

## The stages

**Pieces.** An identity may be cut where the object of a pass changes, or at a gap of more than 12 frames. At each such place, and for each pass, the object that holds most of the eight boxes before is compared with the one that holds most of the eight boxes after. The identity is cut when fewer than nine passes in ten keep the same object, even if they all change together. A change seen by too few passes is also a cut when the same pass takes the person from, or to, another cut nearby.

**Portraits.** A view of the upper body and a view of the legs are placed with the 133 keypoints, and scored by the share that nobody covers and by the confidence of the keypoints. A piece keeps its best view in each of up to six intervals, and a long piece has more of them. The background is removed with YOLO26X-seg. A portrait is a grid of 32 × 32 cells, each with its color and the features of three blocks of a frozen DINOv2 ViT-B/14. A small attention head, one for each kind of view, matches the cells of two portraits in both directions. Faces are read by AdaFace IR-101, one embedding per window of 24 frames.

**Similarity.** Two portraits of a person rarely look the same when the light changes or when a hat comes off. The similarity of a portrait to another one is divided by its average similarity to the portraits taken around the time of that other one.

**Successions.** A piece may follow another if it starts and ends after it and if they share at most 10 frames. Boosted trees and a logistic regression read 33 features of the two pieces, among them the objects of the passes on both sides, the distance and the change of size.

**Search.** The score of an assignment is a weighted sum. Its terms say how likely each piece is to follow the previous piece of its person, how likely a person is to appear and to leave where the first and the last pieces are, and how much better each piece matches its person than any other person, over the whole video, before the piece and after it. The search starts from the identities of the tracks. It exchanges the pieces of two persons from a time on or over an interval, cuts a person or merges two. It applies the change that raises the score most, and stops when no change raises it.

**Frame by frame.** Once the persons are known before and after a contact, boosted trees score each box of its frames against each person who may be there. They read where the person is expected, the objects of the passes and their masks, and the scores of the other boxes and persons. Each frame gives a person at most one box. The decision runs twice, the second time from the result of the first.

**Missed persons.** For a person who has no box in a frame, the candidates are the box of an object of SAM 3 that was this person, a free detection near the path, the whole body rebuilt from the visible part of a mask, and the path between the two ends of the absence. Boosted trees predict what a candidate would bring, and the best one is written when it brings enough.

**Detections of nobody.** The detections that lie on no row are linked into short sequences. SapiensID reads up to four views of each sequence and compares them with the portraits of the persons. One model says whether the sequence shows a person, a second one which absent person it is.

## Use

`holdtrack track --full` runs these stages at the end of the complete system ([FULL.md](FULL.md)). They also run alone, on a folder that holds the tracks of a video, the passes, the detections, the poses and the frames:

```bash
python -m holdtrack.whole_video.run videos/clip --weights weights --sapiensid sapiensid/tasks/sapiensID/src
```

```
videos/clip/
  frames/                        the images, in order
  chain.txt                      the tracks to decide again
  passes/NAME.txt                the tracks of the passes: native, exclusive, guarded, backward, mirrored, native_2xl, exclusive_2xl
  masks/NAME.txt                 the boxes around their masks
  reads/NAME.npz                 the detections: rf_2xl, yolo, yolo_mirrored, dfine
  tracks.txt, reference_boxes.npy, pose133.npz   the base tracks, the box and the 133 keypoints of each of their rows
  faces/                         the aligned faces and their embeddings, optional (FACES.md)
```

The portraits are compared on the GPU and kept in `whole_video/portraits.npz`. The rest runs on the CPU. The result is `whole_video/tracks.txt`. Without `--sapiensid`, the detections of nobody are left out.

`native_2xl` and `exclusive_2xl` are two forward passes started on the boxes of RF-DETR 2XL. The other five start on those of RF-DETR L.

In Python, the decisions run on arrays:

```python
from holdtrack.whole_video.run import Evidence, Models, refine

evidence = Evidence(passes, masks, readings, portraits)
video = evidence.video(frames, identities, boxes)          # boxes: x1, y1, x2, y2, frames from 1
frames, persons, boxes = refine(video, evidence, Models.load("weights/whole_video/models.pkl"))
```

## Models

`python -m holdtrack.fetch_models --weights-dir weights --full` fetches them and verifies each of them.

| File | Model |
|:--|:--|
| `whole_video/models.pkl` | the trees and the weights of the decisions |
| `whole_video/upper_body.pt`, `whole_video/legs.pt` | the two networks that compare portraits |
| `whole_video/projection.npz` | the projection of the DINOv2 features |
| `dinov2_vitb14.pth` | DINOv2 ViT-B/14, from its authors |
| `yolo26x-seg.pt` | YOLO26X-seg, from its authors |
| `sapiensid/` | SapiensID, from its authors; its source is given by `--sapiensid` |

HoldTrack fine-tunes the public AdaFace network to tell apart the persons of one video. Face models are not distributed here. [TRAINING.md](TRAINING.md) gives the command that makes this one, and `run` reads it in `whole_video/faces.pt`. Without this file, `run` reads the embeddings of the public network.

## Learn the decisions again

```bash
python -m holdtrack.whole_video.learn videos/* --out models --sapiensid sapiensid/tasks/sapiensID/src
```

reads annotated videos on which `run` has already compared the portraits, with their annotation in `gt.txt`. It writes one file of models for each of eight groups of videos, learned from the other groups, and `models.pkl`, learned from all of them. Each stage learns from the decisions of the stage before, made on each video by models that did not learn from it. [`whole_video_training.py`](../research/replays/whole_video_training.py) does the same from the stored outputs of the 57 annotated videos of DanceTrack.
