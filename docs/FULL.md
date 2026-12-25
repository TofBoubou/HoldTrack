# The complete system

    holdtrack track clip.mp4 --full --faces

runs the system of the paper, except its learned readers and the motion of the edges, from the pixels to the final tracks, and renders the video. It writes the same three outputs as the light command, `tracks.txt`, `masks/` and `tracks.mp4`. Without `--faces`, no face is read.

## What runs

1. **Detectors.** RF-DETR 2XL at 1120, RF-DETR L at 1344, YOLO26X, YOLO26X on the mirrored frame, D-FINE-L.
2. **Tracker passes.** Five SAM 3 passes started on the boxes of RF-DETR L (native, exclusive, guarded, backward and mirrored) and two started on the boxes of RF-DETR 2XL (native and exclusive). The passes are projected on the ByteTrack tracks of RF-DETR 2XL (`holdtrack.sam.passes`).
3. **Base tracks.** Vote of the first three forward passes, fusion of the five detector views, track-level steps (`holdtrack.pipeline`, configuration `full`).
4. **Boxes.** The detector reads every frame again (mirrored, at 1280, by bands, on crops). Around the reference boxes, 17 keypoints, 133 keypoints and a body mesh are read. Two correctors then write the reference boxes and the final boxes (`holdtrack.boxes`).
5. **Identities at contact.** Three appearance stages on the video, the twelve steps of the identity chain (`holdtrack.identity`), with `--faces` the face steps (`holdtrack.faces`), then the relay in place, its check and the assembly.
6. **Identities over the whole video.** Pieces of tracks, portraits, search of the assignment, decision frame by frame at contact, missed persons (`holdtrack.whole_video`, [WHOLE_VIDEO.md](WHOLE_VIDEO.md)).

Every stage writes its output in `<out>/work/`. A second call reuses the stages that are finished.

Up to the end of stage 5, a video of 603 frames with five dancers takes 54 minutes on one A40, or 5.4 seconds per frame, model loading included and without the two passes started on RF-DETR 2XL. The detectors, five passes and the base tracks take 25 minutes, the box reads 16, the poses and the mesh 5, the appearance stages and the identity chain 6, and the rendering 2. The frozen output of these stages on this video was computed on other GPUs. Against it, the command produces 3,008 of the 3,009 rows, each with the same identity, and 98.0% of the boxes are within one pixel.

The learned readers of the paper run between stages 5 and 6. The package does not contain them. The replay data hold their output for the test videos and for the 57 annotated videos ([REPRODUCE.md](REPRODUCE.md)). On these 57 videos, HOTA is 0.28 lower without them. The small network that shifts the left and right edges by their motion is not in the package either, and adds 0.06 HOTA. The command runs the seven passes read on these 57 videos. On the test set, stage 6 also reads four passes started from a second RF-DETR L, trained on 65 annotated videos.

## Models

The weights of stages 1 to 3 are read in `--weights-dir`, as for the light command, and D-FINE needs its official source (`--dfine-source`). Stages 4 to 6 read the following files from the same folder:

| file | model |
| --- | --- |
| `rf_2xl.pth` | RF-DETR 2XL, read again by the box stages |
| `corrector/reference_trees.pkl`, `corrector/reference_network_0.pt`, `corrector/reference_network_1.pt` | reference corrector |
| `corrector/trees.pkl`, `corrector/network_0.pt`, `corrector/network_1.pt`, `corrector/pose_thresholds.json` | full corrector |
| `identity/appearance.pt` | appearance network of the identity chain |
| `whole_video/models.pkl`, `whole_video/upper_body.pt`, `whole_video/legs.pt`, `whole_video/projection.npz` | decisions and portraits over the whole video |
| `pose133.onnx` | RTMW-L, 133 keypoints, from the MMPose release |
| `dinov2_vitb14.pth` | DINOv2 ViT-B/14, from its authors |
| `yolo26x-seg.pt` | YOLO26X-seg, from its authors |
| `sapiensid/` | SapiensID, from its authors; its source is given by `--sapiensid-source` |
| `sam3d_body/` | weights of SAM 3D Body (`facebook/sam-3d-body-dinov3`); its source is given by `--mesh-source` |

One command fetches these files and verifies each of them:

    python -m holdtrack.fetch_models --weights-dir weights --full

SAM 3 and SAM 3D Body are gated on Hugging Face. Accept their license there, then log in (`huggingface-cli login`) or set `HF_TOKEN`. ViTPose++ huge (17 keypoints) is downloaded from Hugging Face at the first run. Sources, revisions and checksums of the models of the boxes are in [BOXES.md](BOXES.md).

    holdtrack track clip.mp4 --full --faces --dfine-source D-FINE --mesh-source sam-3d-body \
        --sapiensid-source sapiensid/tasks/sapiensID/src

The source of SapiensID is `https://github.com/mk-minchul/sapiensid` at commit `a8d8011117db23f20c7ade3bc38e8075810ac886`. Without `--sapiensid-source`, the persons whom only the detectors see are left out.

Files of stages 4 and 5 stored elsewhere are named in a `models.json`, given by `--models` or placed in the weights folder. The command writes this file at its first run, with the paths it found.

## Environments

The stages have requirements that do not install together. Each of four options gives an interpreter to a group of stages. Without them, every stage runs in the current interpreter.

| option | stages | needs |
| --- | --- | --- |
| `--boxes-python` | box reads, correctors, 17 keypoints, appearance, identity chain, whole video | `pip install -e ".[boxes,identity,whole-video]"` |
| `--pose-python` | 133 keypoints | `pip install -e ".[pose]"` |
| `--mesh-python` | body mesh | `pip install -e .` and the requirements of SAM 3D Body |
| `--faces-python` | face tables, with `--faces` | `pip install -e ".[faces]"` |

## Frame rate and short clips

The system was built at 20 frames per second. The identity chain reads its durations in seconds and takes the frame rate of the video, and the stages over the whole video count in frames. The base drops a track of 2.75 s or less (55 frames at 20 frames per second). A clip that is itself that short keeps every track.

## Faces

`--faces` adds the face steps (`holdtrack.faces`) between the identity chain and the relay, and the faces among the portraits of the whole video, as described in [FACES.md](FACES.md).
