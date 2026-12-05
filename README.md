# Smart Attendance

Face-recognition attendance desktop app. Work in progress: the 2023 thesis version is being cleaned up.

## Pretrained model

Smart Attendance uses a pretrained **FaceNet** model as its feature extractor:

- FaceNet implementation and training by David Sandberg — [davidsandberg/facenet](https://github.com/davidsandberg/facenet) (trained on MS-Celeb-1M)
- Keras conversion by Hiroki Taniai — [nyoki-mtl/keras-facenet](https://github.com/nyoki-mtl/keras-facenet)

The model weights are not redistributed in this repository.
