<div align="center">

# HoldTrack

**Two decisions at contact in multi-person tracking**

**91.6 HOTA on the DanceTrack test set**, with 91.6 DetA, 91.6 AssA, 96.8 MOTA and 97.6 IDF1

**91.2 HOTA on SportsMOT** and **70.5 HOTA on MOT17**

[Paper (Zenodo, DOI 10.5281/zenodo.24801066)](https://doi.org/10.5281/zenodo.24801066), arXiv link coming soon | [Project page](https://tofboubou.github.io/HoldTrack/) | [Weights](https://huggingface.co/TheophaneBourdon/HoldTrack) | [Data](https://huggingface.co/datasets/TheophaneBourdon/HoldTrack-data) | [Run it](#run-it-on-your-video) | [Citation](#citation)

<img src="assets/demo.webp" width="100%" alt="One scene of DanceTrack, twice: the forward vote of the base system above, HoldTrack below, on the same boxes. The thick box follows one dancer with the color and the number of her identity.">

<sub>One scene of DanceTrack (<code>dancetrack0037</code>, 5 s to 16 s). Top: the forward vote of the base system. Bottom: HoldTrack, on the same boxes. The thick box follows one dancer, with the color and the number of the identity she carries. In the base system she becomes 8 after a contact, then 2, the number of another dancer. In HoldTrack she is 6 again after each contact.</sub>

<img src="assets/dancetrack-scores.png" width="100%" alt="DetA and AssA on the DanceTrack test set. HoldTrack scores 91.6 HOTA.">

</div>

## Run it on your video

```bash
holdtrack track clip.mp4
```

writes `clip_holdtrack/tracks.txt` (one row per box: frame, identity, left, top, width, height), `clip_holdtrack/masks/` and `clip_holdtrack/tracks.mp4`, the video with one color per identity.

By default the command runs the light base system, with one detector and one SAM 3 pass. It scores 83.6 HOTA on the DanceTrack test set and runs at 2.2 frames per second on one RTX 5080. With `--full --faces`, it runs the complete system, except the learned readers: five detector views, seven tracker passes, the corrected boxes, the identity chain and the stages over the whole video ([docs/FULL.md](docs/FULL.md)). You download the two face models yourself ([docs/FACES.md](docs/FACES.md)). `--full` alone runs the same system without faces.

## Two decisions at contact

A strong tracker built on SAM 3 still loses points on DanceTrack, and about three quarters of what oracle corrections recover is lost when dancers touch. HoldTrack runs several models over the whole video and uses them for two decisions.

- **Which person keeps an identity.** A chain of 21 steps first corrects single links, boxes and pairs of identities. It combines faces, appearance, position and tracker passes that differ in memory update, in temporal direction or by mirroring. These cues err in different ways. When two forward passes are wrong on the same box, they pick the same wrong person 22.9% of the time, and a forward and a backward pass only 9.9% of the time. The tracks are then cut where passes switch objects, and all the pieces of the video are assigned to persons together.
- **Where the box of a partly occluded person ends.** DanceTrack annotates the full extent of every person, including the parts hidden by another dancer. A small corrector learns it from the outputs of detectors, pose estimators, a 3D body mesh and the tracker masks. The tracker itself is not fine-tuned.

<img src="assets/figure1.png" width="100%" alt="(a) Identities that each pass gives one dancer through a four-second occlusion, and the masks of the tracker. (b) Boxes of a partly occluded dancer: the mask stops at the visible body, the corrected box follows the annotation. (c) DetA against AssA on the DanceTrack test set.">

## From a contact to the whole video

Two dancers who look the same can leave a contact without any cue that separates them there, although each of them is visible elsewhere in the video. HoldTrack first corrects the identities at the contacts, then decides them again with the whole video in view. The scores are HOTA on the 57 annotated videos of DanceTrack. No video is processed by networks or trees that learned from it ([docs/TRAINING.md](docs/TRAINING.md)).

| Stage | What it decides | HOTA | Gain |
|:--|:--|:-:|:-:|
| Base system | three SAM 3 passes, their vote, five detector views | 83.1 | |
| Contact chain | links, boxes and pairs of identities, from cues that err differently | 86.0 | +2.9 |
| Learned readers | intervals and tracklets, with three networks | 86.7 | +0.7 |
| Whole video | which pieces of tracks belong to one person | 87.1 | +0.5 |
| Frame by frame | each box inside a contact, once the persons are known around it | 87.2 | +0.1 |
| Missed persons | boxes for the persons who have none | 87.4 | +0.2 |
| Box corrector | the edges of every box, then a small shift by their motion | **89.5** | +2.2 |

The stage over the whole video works as follows.

1. **Pieces.** An identity is cut where more than one pass in ten changes object. The 57 videos give 3,791 pieces, and 99.5% of the matched boxes of a piece belong to one person.
2. **Portraits.** Each piece is described by its faces and by portraits of the upper body and of the legs, spread over its duration. Two small networks on frozen DINOv2 features compare the portraits cell by cell. The similarity to a portrait is divided by the average similarity to the portraits taken around the same time, since a whole group can change at once when the light changes.
3. **Score.** An assignment of the pieces to persons is scored by three kinds of terms: how likely a piece is to follow the previous piece of its person, how likely a person is to appear or to leave there, and how much better the portraits and faces of a piece match its person than any other person, over the whole video. The weights are learned by ranking the true assignment above its neighbors.
4. **Search.** The change that raises the score most is applied, then the next one, until no change raises it.

Once the persons are known on both sides of a contact, boosted trees decide its frames one at a time. The persons who have no box are then looked for in the masks and in the detections that no track uses. The code is in [`holdtrack.whole_video`](holdtrack/whole_video/) ([docs](docs/WHOLE_VIDEO.md)).

## Results

DanceTrack test set. † marks methods that also train on the validation set. Our rows run offline.

| Method | HOTA | DetA | AssA | MOTA | IDF1 |
|:--|:-:|:-:|:-:|:-:|:-:|
| ByteTrack | 47.7 | 71.0 | 32.1 | 89.6 | 53.9 |
| SUSHI (offline) | 63.3 | 80.1 | 50.1 | 88.7 | 63.4 |
| MOTRv2 | 69.9 | 83.0 | 59.0 | 91.9 | 71.7 |
| MOTIP | 72.0 | 81.8 | 63.5 | 91.9 | 76.8 |
| SAM2MOT | 75.8 | 79.7 | 72.2 | 88.5 | 83.9 |
| MOTIP2-X † | 77.1 | 85.4 | 69.8 | 93.3 | 81.2 |
| LiAM-SAM, RF-DETR | 79.6 | 87.3 | 72.6 | 94.3 | 83.6 |
| *Ours, without the two decisions* | | | | | |
| Light base system † | 83.6 | 88.6 | 78.9 | 95.7 | 89.1 |
| Base system † | 84.6 | 88.6 | 80.9 | 95.9 | 90.4 |
| *Ours, with the two decisions* | | | | | |
| Contact chain, no face model † | 87.9 | 90.7 | 85.1 | 96.4 | 92.8 |
| Contact chain † | 89.4 | 91.0 | 87.9 | 96.4 | 94.8 |
| **HoldTrack** † | **91.6** | **91.6** | **91.6** | **96.8** | **97.6** |

Rows of other trackers are copied from each paper. The rows of the contact chain have the identities of the chain alone, with the corrected boxes.

On the test set, each decision also helps alone.

| | HOTA | DetA | AssA |
|:--|:-:|:-:|:-:|
| Base system | 84.6 | 88.6 | 80.9 |
| + corrected boxes | 86.2 | 90.5 | 82.1 |
| + identities | 89.8 | 89.7 | 90.0 |
| Both (HoldTrack) | **91.6** | **91.6** | **91.6** |

The same corrected boxes raise the light base system from 83.6 to 85.2 HOTA, as much as they raise the base system.

On the MOT17 test set with private detections, a version of HoldTrack adapted to this benchmark scores 70.5 HOTA, the highest among published trackers.

| Method | HOTA | DetA | AssA | MOTA | IDF1 |
|:--|:-:|:-:|:-:|:-:|:-:|
| ByteTrack | 63.1 | 64.5 | 62.0 | 80.3 | 77.3 |
| SUSHI | 66.5 | 65.5 | 67.8 | 81.1 | 83.1 |
| TrackTrack | 67.1 | 66.4 | 68.2 | 81.8 | 83.1 |
| CoNo-Link | 67.1 | 66.7 | 67.8 | 82.7 | 83.7 |
| SPAM | 67.5 | 65.4 | 70.0 | 80.7 | 84.6 |
| **HoldTrack** | **70.5** | **69.3** | **72.3** | **84.8** | **86.4** |

Its learned parts are trained again, on the MOT17 training videos or on the tracks of each video, and its steps are selected again on held-out videos ([docs/MOT17.md](docs/MOT17.md)).

### SportsMOT

On the SportsMOT test set, HoldTrack scores **91.2 HOTA**. This version uses the benchmark's public YOLOX detections and learns to link track pieces over the whole video. It runs without SAM 3 or face models. [docs/SPORTSMOT.md](docs/SPORTSMOT.md) explains how to run and train it, and the code is in [`holdtrack.sportsmot`](holdtrack/sportsmot/).

| Method | HOTA | DetA | AssA | MOTA | IDF1 |
|:--|:-:|:-:|:-:|:-:|:-:|
| ByteTrack | 64.1 | 78.5 | 52.3 | 95.9 | 71.4 |
| MixSort-OC | 74.1 | 88.5 | 62.0 | 96.5 | 74.4 |
| Deep-EIoU | 77.2 | 88.2 | 67.7 | 96.3 | 79.8 |
| GTA | 81.0 | 88.2 | 74.5 | 96.3 | 86.5 |
| MeMoSORT | 82.1 | 89.3 | 75.6 | 97.0 | 86.4 |
| NOOUGAT (offline) | 85.6 | – | 83.0 | 95.9 | 92.3 |
| SAM 3-Deep-EIoU | 87.2 | – | 84.2 | 98.1 | 93.6 |
| **HoldTrack** | **91.2** | **90.9** | **91.5** | **98.5** | **98.7** |

## Pieces for your tracker

Each piece is a module of the package with its own entry point, so you can use it in another tracker.

- **Agreement of a backward and a mirrored pass** ([`holdtrack.identity.agree`](holdtrack/identity/agree.py), [docs](docs/AGREEMENT.md)). Two more passes of a SAM 2 or SAM 3 tracker, one backward in time and one on the mirrored video, correct the identities of the forward pass where both agree against it. It needs no training and no face model, and adds 0.93 HOTA to one SAM 3 pass and 0.50 to our base system on the 57 annotated videos of DanceTrack.
- **The identity chain** ([`holdtrack.identity`](holdtrack/identity/), [docs](docs/IDENTITY.md)), in its twelve steps without faces. Started from ByteTrack identities on our boxes, it takes the 57 annotated videos from 58.8 to 82.8 HOTA.
- **Identity over the whole video** ([`holdtrack.whole_video`](holdtrack/whole_video/), [docs](docs/WHOLE_VIDEO.md)). Placed directly on the base system, without the chain or the readers, the three stages over the whole video add 3.9 HOTA on the 57 annotated videos. They read the tracks of a video, the passes, the detections and the frames.
- **The box corrector** ([`holdtrack.boxes`](holdtrack/boxes/), [docs](docs/BOXES.md)) moves each box edge toward the full extent of the person, from the outputs of frozen models. On the test set it raises the light base system from 83.6 to 85.2 HOTA and the base system from 84.6 to 86.2. It also works on the tracks of a published tracker. On OC-SORT (53.9 HOTA in our replay), it keeps the same rows and identities and raises HOTA to 55.6 and DetA from 80.1 to 83.5. The corrector reads the masks of the three forward SAM 3 passes.
- **Identities and missed persons on street videos** ([`holdtrack.identity.returns`](holdtrack/identity/returns.py), [`holdtrack.mot17`](holdtrack/mot17/), [`holdtrack.steps.finishing`](holdtrack/steps/finishing.py), [docs](docs/MOT17.md)). An identity that comes back after an absence is cut when the person could not have reached that place, and a classifier fitted on the tracks themselves links the tracklets again. The identities are then decided over the whole video, boxes are added for the persons who have none, gaps are filled under camera motion and box edges are smoothed. On whole MOT17 training videos held out from every model, these steps raise HOTA from 63.36 to 68.55.
- **The exclusive memory update** for SAM 3, without training ([`holdtrack/sam/memory.py`](holdtrack/sam/memory.py), `MemoryPolicy`). A pixel covered by several masks is stored only in the memory of the mask with the highest logit.
- **Two analysis tools** ([`holdtrack.analysis`](holdtrack/analysis/), [docs](docs/ANALYSIS.md)). The first shows where a tracker loses HOTA, split between identities, boxes, missed persons and false boxes, at contact and away from it. The second measures whether several passes of a tracker make the same identity errors.

## Reproduce our numbers

The scripts of [`research/replays/`](research/replays/) run the package on the stored outputs of the models, on a CPU, and compare with the frozen system. The stored outputs are on [Hugging Face](https://huggingface.co/datasets/TheophaneBourdon/HoldTrack-data).

| Replay | Result |
|:--|:--|
| [`whole_video.py`](research/replays/whole_video.py) | the stages over the whole video on the 35 test videos: the 35 files of the submission of HoldTrack (91.6 HOTA), byte-identical |
| [`whole_video.py`](research/replays/whole_video.py)` ... annotated57` | the same stages on the 57 annotated videos, each with models trained on other videos: the 57 files of the frozen system, byte-identical |
| [`whole_video_training.py`](research/replays/whole_video_training.py) | the decisions over the whole video learned again from the 57 annotated videos |
| [`chain_test35.py`](research/replays/chain_test35.py) | from the model outputs to the tracks of the contact chain without faces on the 35 test videos: byte-identical to its submission (87.9 HOTA) |
| [`faces_chain_test35.py`](research/replays/faces_chain_test35.py) | the face steps, the relay and the assembly on the 35 test videos: byte-identical to the submission of the contact chain (89.4 HOTA) |
| [`identity_steps_test.py`](research/replays/identity_steps_test.py), [`identity_steps_annotated57.py`](research/replays/identity_steps_annotated57.py) | the identities after each step of the chain, on the test set and on the 57 annotated videos: no row differs |
| [`identity_agree.py`](research/replays/identity_agree.py) | the agreement module alone |
| the contact chain from the pixels, on a rented A40 | one test video of 603 frames: 3,008 of the 3,009 rows of its submission without faces, each with the same identity, 98.0% of the boxes within one pixel |
| `holdtrack track`, from the pixels, on a rented A40 | the same video with the light system: the same identity on every row as its frozen output, boxes within 0.03 pixel (median) |
| [`faces_second_eye.py`](research/replays/faces_second_eye.py) | the second face model on 92 videos: the six outputs are identical |
| `holdtrack.faces`, from the frames and the poses, on a rented A40 | two test videos, the two face models fetched from their authors: the same identity on every row as the submission of the contact chain |
| [`mot17_test.py`](research/replays/mot17_test.py) | the steps after the box corrector on the seven MOT17 test videos: the 14 files of the submission (70.5 HOTA), byte-identical |
| `python -m holdtrack.boxes.training`, on the stored tables | the MOT17 box corrector, its trees fitted again and averaged with its four networks: the corrected boxes of the submission, within 0.00001 pixel |
| [`analysis_where_lost.py`](research/replays/analysis_where_lost.py), [`analysis_shared_errors.py`](research/replays/analysis_shared_errors.py) | the two analyses of the paper |

The replays of the stages over the whole video start from the stored output of the learned readers. On a new video, `holdtrack track --full` goes from the contact chain to the whole video without them, which costs 0.28 HOTA on the 57 annotated videos, and without the small network that shifts the edges by their motion, which costs 0.06. It runs the seven passes read on these 57 videos. On the test set, the stages also read four passes started from a second RF-DETR L, trained on 65 annotated videos.

## Repository

| Folder | Content |
|:--|:--|
| [`holdtrack/`](holdtrack/) | The package: `track` (one command), `sam` (SAM 3 passes and memory updates), `pipeline` (vote, detector fusion, track-level steps), `boxes` (box corrector), `identity` (identity chain), `faces`, `whole_video` (identities and missed persons over the whole video), `mot17`, `sportsmot`, `analysis`, `render`. |
| [`docs/`](docs/) | One page per part: the complete system, the box corrector, the identity chain, the whole video, the agreement module, faces, analysis, SAM passes, training, MOT17, SportsMOT, reproduction. |
| [`research/replays/`](research/replays/) | Replays of the package against the frozen system. |

## Getting started

```bash
pip install -e ".[sam,detect,identity,eval]"     # Python 3.12, one 16 GB GPU
python -m holdtrack.fetch_models --weights-dir weights   # fetch and verify the models (--full: complete system)
holdtrack track clip.mp4                         # light system: tracks, masks, video
holdtrack track clip.mp4 --full                  # complete system, without faces
holdtrack track clip.mp4 --full --faces          # complete system
holdtrack evaluate --tracks tracks.txt --gt gt/gt.txt --out metrics.json
python -m holdtrack.sportsmot.run VIDEO --weights weights   # team sports, see docs/SPORTSMOT.md
```

The weights of HoldTrack are on [Hugging Face](https://huggingface.co/TheophaneBourdon/HoldTrack). SAM 3 and SAM 3D Body come from their authors, once you accept their licenses there. [docs/REPRODUCE.md](docs/REPRODUCE.md) lists the model files and every configuration, [docs/FULL.md](docs/FULL.md) the stages, models and environments of the complete system, and [docs/TRAINING.md](docs/TRAINING.md) the training of the detectors and of the stages over the whole video.

## Roadmap

HoldTrack is under active development: results, weights and features will be added here.

- A Colab notebook and a demo to run HoldTrack on your own video.
- DanceTrack-Hard: the hardest annotated videos as a separate benchmark, with an evaluation script.

## Contact

HoldTrack is developed by Théophane Bourdon. For questions, collaborations or opportunities in multi-object tracking and video understanding, write to theophane.bourdon@ensta.fr. Bug reports and pull requests are welcome.

## Citation

If you use HoldTrack, its code, its weights or its outputs, please cite the paper. Until the arXiv version is online, cite the Zenodo preprint:

```bibtex
@misc{bourdon2026holdtrack,
  title     = {HoldTrack: Two Decisions at Contact in Multi-Person Tracking},
  author    = {Bourdon, Th{\'e}ophane},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24801066},
  url       = {https://doi.org/10.5281/zenodo.24801066}
}
```

## License

Code under [Apache-2.0](LICENSE). Models and fonts keep their upstream licenses, listed in [LICENSES](LICENSES/). Face embeddings are compared only within a video, and the two face models are not redistributed.
