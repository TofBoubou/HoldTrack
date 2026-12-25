# HoldTrack on SportsMOT

SportsMOT films basketball, volleyball and football with a moving camera. Teammates wear the same clothes, players leave the image and return, and only the players are annotated. HoldTrack runs on it with the same two decisions as on DanceTrack, from the public detector of the benchmark. It uses neither SAM 3 nor faces. It scores 91.2 HOTA on the test set.

## Run it

```bash
pip install -e ".[sportsmot]"
python -m holdtrack.fetch_models --weights-dir weights --sportsmot
python -m holdtrack.sportsmot.run dataset/test/* --weights weights --output tracks
```

Each video is a sequence of the benchmark (`img1/` and `seqinfo.ini`) or a folder of images. `tracks/VIDEO.txt` has one MOT row per box, in the format of the evaluation server. The readings of the networks are kept in `work/VIDEO/`. A run that is stopped starts again from the last file written, and a second run only takes the decisions, on the CPU.

From Python:

```python
from pathlib import Path

from holdtrack.sportsmot.run import Decisions, Networks, Store, decide_boxes, read, track
from holdtrack.sportsmot.video import Clip

weights = Path("weights")
networks, decisions = Networks(weights), Decisions.load(weights / "sportsmot/whole_video.pkl")
clip, store = Clip.of_folder("dataset/test/VIDEO"), Store(Path("work/VIDEO"))
readings = read(clip, networks, store)
boxes = decide_boxes(clip, readings.detections, networks, store)
frames, players, boxes = track(clip, readings, boxes, decisions)
```

## Steps

| Step | Module | What it does |
|:--|:--|:--|
| Detections | [`detector`](../holdtrack/sportsmot/detector.py) | reads each image with the public YOLOX-X, at 800 by 1440 |
| Camera motion | [`motion`](../holdtrack/sportsmot/motion.py) | one homography between consecutive frames, on the background |
| Pieces | [`pieces`](../holdtrack/sportsmot/pieces.py) | short tracks that hold one player each |
| Motion trackers | [`trackers`](../holdtrack/sportsmot/trackers.py) | four trackers without learning, whose opinions the links read |
| Links | [`links`](../holdtrack/sportsmot/links.py) | how likely a piece is to follow another one |
| Portraits | [`portraits`](../holdtrack/sportsmot/portraits.py) | which pieces look alike, and which persons play |
| Identity decision | [`identities`](../holdtrack/sportsmot/identities.py) | gives each piece to a player, over the whole video |
| Finishing | [`finishing`](../holdtrack/sportsmot/finishing.py) | removes the persons who do not play, fills short gaps |
| Box decision | [`boxes`](../holdtrack/sportsmot/boxes.py) | the four edges of each box |

**Camera motion.** The players and the graphics of the broadcast are masked. For each pair of frames, a homography and a similarity are fitted on corners followed by optical flow, and the shift that most players share and the previous motion are tried as well. The one that lays the two backgrounds best on each other is kept.

**Pieces.** A box is linked to a box of the next frame when each is the best match of the other, at an IoU of at least 0.25 after the camera motion and the speed of the player are applied. The link is cut when a third box has an IoU above 0.7 times that of the link. Runs of at least 6 boxes are the pieces. On the validation set, 99.8% of the matched boxes of a piece belong to one player.

**Links.** A piece may follow another if it starts and ends after it and if they share at most 8 frames. Trees and a logistic regression read 31 features. 24 describe the two ends of the pieces under the camera motion: distance, speed, size, occlusion, scores and number of players present. The other seven say whether the four motion trackers join the two pieces.

**Portraits.** A piece has one portrait for every 12 frames, the least covered one. A DINOv2 ViT-B/14, trained further on the benchmark, turns each portrait into a vector and a weight that says how much it shows.

**Identity decision.** The score of an assignment of the pieces to players and its search are those of [`holdtrack.whole_video`](../holdtrack/whole_video/) ([WHOLE_VIDEO.md](WHOLE_VIDEO.md)), with the same code. The search starts from the best chaining of the pieces. A box in no piece then goes to the absent player whose path crosses it.

**Persons who do not play.** The detector also finds referees, coaches and substitutes. A DINOv2 ViT-S/14 scores one view of each person for every 12 frames, and a person whose average score is under a threshold is removed.

**Box decision.** The box is the average of two estimates. The first is the mean of the detector over four views of the image, two sizes and their mirror images. The second comes from a DINOv2 ViT-B/14 that reads an enlarged crop of the player and finds the position of each edge.

**Gaps.** A gap of at most 12 frames is filled with a weak detection on the path of the player, or else with the path itself, interpolated between the two ends under the camera motion.

## Measured on the validation set

Every learned part is trained on the 45 training videos only. The base tracker is the forward motion tracker with enlarged boxes.

| Step | HOTA | DetA | AssA |
|:--|:-:|:-:|:-:|
| Base tracker | 75.0 | 88.4 | 63.7 |
| Pieces, best chaining | 79.7 | 88.4 | 71.9 |
| + portraits, whole video | 90.1 | 89.2 | 91.0 |
| + persons who do not play removed | 90.4 | 89.8 | 91.0 |
| + gaps filled | 90.8 | 90.2 | 91.5 |
| + box network | 91.1 | 90.5 | 91.8 |
| + four views | **91.3** | **90.7** | **92.0** |

## Compared with the submission

Started from the readings of the networks kept from the submission, `track` writes its 150 files byte-identical, and `holdtrack.sportsmot.training` learns the same decisions from those of the training set. Run from the images of two test videos, the command finds the same players and the same number of boxes, with a median difference under 0.01 pixel. Scored against the files of the submission, its tracks reach 99.98 and 100.00 HOTA.

## Training

Each video is a sequence of the benchmark with its annotation in `gt/gt.txt`.

**Networks.** The three networks start from the public DINOv2, downloaded at the first run. Each command cuts its crops once, keeps them in `work/`, then trains on one GPU.

```bash
python -m holdtrack.sportsmot.network_training portraits dataset/{train,val}/* --out weights/sportsmot/portraits.pt
python -m holdtrack.sportsmot.network_training boxes     dataset/{train,val}/* --out weights/sportsmot/boxes.pt
python -m holdtrack.sportsmot.network_training players   dataset/{train,val}/* --out weights/sportsmot/players.pt
```

| | Portraits | Boxes | Players |
|:--|:--|:--|:--|
| Backbone | DINOv2 ViT-B/14 | DINOv2 ViT-B/14 | DINOv2 ViT-S/14 |
| Input | 280 by 140 | 280 by 196 | 224 by 168 |
| Frozen blocks | 4 | 3 | 0 |
| Batch | up to 10 players of a video, two moments, four portraits each | 48 | 32 |
| Steps, test set | 7,000 | 9,000 | 3,000 |
| Steps, validation set | 5,000 | 6,000 | 2,000 |
| Learning rate, backbone and head | 4e-5 and 5e-4 | 8e-5 and 4e-4 | 1.5e-5 and 5e-4 |
| Weights kept | last step | moving average | last step |

The portrait network answers the question of the tracker: these players were seen before, the same ones are seen now, who is who? The box network learns from annotated boxes that are moved at random. The player network separates the annotated players from the other persons that the public YOLO26X finds in the training videos.

**Decisions.** The links, the weights of the search and the threshold of the players are learned on the 45 training videos. A video must be read by networks that did not learn from its match, so the 12 training matches are split in two halves, and each half is read with networks trained on the other one, for 3,000 steps (portraits) and 2,000 steps (players).

```bash
python -m holdtrack.sportsmot.run HALF_A/* --read-only --weights weights_without_a --detector yolox_x_sports_train.pth.tar
python -m holdtrack.sportsmot.run HALF_B/* --read-only --weights weights_without_b --detector yolox_x_sports_train.pth.tar
python -m holdtrack.sportsmot.training dataset/train/* --work work --out weights/sportsmot/whole_video.pkl
```

One half holds the matches `-6Os86HzwCs`, `1yHWGw8DH4A`, `4LXTUim5anY`, `CW0mQbgYIF4`, `HdiyOtliFiw` and `gQNyhv8y0QY`, the other one `1LwtoLPw2TU`, `2j7kLB-vEEk`, `ApPxnw_Jffg`, `Dk3EpDDa3o0`, `dChHNGIfm4Y` and `iIxMOsCGH58`.

**Detector.** Two public YOLOX-X are used as they are: the one trained on the training set, published with MixSort (`yolox_x_sports_train.pth.tar`), for the training and the validation, and the one trained on the training and validation sets, which `fetch_models --sportsmot` downloads, for the test set.
