# Differential Face Morphing Attack Detection

Computer Vision course project, Sapienza University of Rome.

Students: Abu Bakkar Siddikk and Nayeema Islam

Supervisor: Prof. Marco Raoul Marini

## What is this project?

Face recognition systems can be fooled by a morphed photo. A morph is made by blending the faces of two people into one photo. The photo can look like both people, so both of them may pass a face check with the same document photo.

This project builds a differential detector for this problem. Differential means the system compares two photos. One photo is the document photo, which may be a morph. The other photo is a live photo of the person who is present. The system studies the relation between the two photos and decides if the document photo is real or suspected as a morph.

## Existing project and its limitation

We started from an existing open source face recognition attendance system based on YuNet and SFace. That system can detect a face and recognise who the person is. Its limitation is simple. It cannot tell if the document photo itself was created by morphing two faces.

Our work adds a new detection layer on top of that idea. We do not train a new face recognition model. We use YuNet, MediaPipe and SFace as ready tools, and we build clear and interpretable clues from their output.

## What is new in our work?

Our detector is handcrafted, interpretable and runs on CPU. It combines three families of clues.

### 1. Identity clues

We use SFace embeddings to study identity geometry. We measure cosine similarity, distance from a bona fide baseline, similarity asymmetry and orthogonal residual. A real pair and a morph pair behave differently in this space.

### 2. Texture clues

Morphing leaves small texture traces. Blending and warping can create blur, ghost edges and local noise changes. We measure these traces with simple image processing clues.

### 3. Shape clues

We use MediaPipe Face Mesh with 468 landmarks. We compare landmark geometry between the document photo and the live photo. A morph can create small shape inconsistencies that a real pair does not show.

The three clue families are combined with a simple fusion model. Every clue has a clear meaning, so the decision can be explained step by step.

## Morph synthesis

For our experiments we created morphs ourselves. We used landmark based triangulation, warping and blending. MediaPipe provides 468 landmarks, which gives a much better morph than a detector with only 5 landmarks.

YuNet is used for face detection and alignment. MediaPipe is used for landmarks and shape clues. SFace is used only for embeddings.

## Evaluation protocol

We used the FRLL face dataset and a leak free pair protocol.

A bona fide pair contains two different photos of the same person. A morph pair contains a morph photo and a live photo of one contributor. The live photo is never one of the source photos used to build the morph.

We used pair grouped cross validation. The same source pair with different blending values never appears in both training and test data. Identities are also separated across folds. This makes the result honest and avoids leakage.

## Results

Our fusion detector reached AUC 1.000 and accuracy 99.5 percent on our FRLL protocol. A simple cosine similarity baseline reached AUC 0.982 and accuracy 92.5 percent.

We also ran an ablation study. Identity clues alone are strong, and texture and shape clues improve the decision further. The full numbers, ROC curve, DET curve and ablation figures are in the results and figures folders.

These results are for frontal and controlled FRLL images. They are not a claim for real passport deployment.

## Project structure

```text
src/
  landmarks.py    Face detection, alignment and MediaPipe landmarks
  morph.py        Landmark based morph synthesis
  features.py     Identity, texture and shape clues
  metrics.py      AUC, EER and DET metrics
  evaluate.py     Leak free evaluation and ablation study
  architecture.py Architecture diagram generation
demo.py           Single pair demo
make_morph.py     Create a morph from two photos
tests/            Unit tests
results/          Evaluation results
figures/          ROC, DET, ablation and architecture figures
```

## How to run

Install the requirements first.

```bash
pip install -r requirements.txt
python download_models.py
```

Run the full evaluation.

```bash
python -m src.evaluate
```

Run the tests.

```bash
python -m pytest tests -v
```

Test your own two photos with the demo. Put your photos in the my_photos folder and follow the instructions in demo.py.

### Individual photo evaluation

Put three photos in the my_photos folder. Use one clear frontal photo of the first person, one clear frontal photo of the second person, and one different live photo of the first person.

First create a morph from the two people.

```bash
python make_morph.py --a my_photos/abu.jpg --b my_photos/friend.jpg --alpha 0.5 --out my_photos/morph.jpg
```

Then test the real photo pair. The suspect photo is the real document photo and the live photo is a different photo of the same person.

```bash
python demo.py --suspect my_photos/abu.jpg --live my_photos/abu_live.jpg
```

Then test the morph photo pair. The suspect photo is the morph and the live photo is the same live photo.

```bash
python demo.py --suspect my_photos/morph.jpg --live my_photos/abu_live.jpg
```

The demo prints the morph score, the threshold, the decision and the clue values. A single photo test is reported by score and decision. AUC and accuracy come only from the full dataset evaluation.

## Limitations

The dataset contains frontal and controlled images. Real document photos can have different light, pose, age and image quality. Our morphs are landmark based morphs, so other morphing methods may leave different traces. The detector is a course project and a research prototype, not a certified system.

## References

Scherhag, U. et al. Face Recognition Systems Under Morphing Attacks. IEEE Access, 2019.

Huber, M. et al. SYN-MAD. 2022.

YuNet and SFace models from the OpenCV Zoo.

MediaPipe Face Landmarker from Google.

## License

This repository is for academic and educational use.
