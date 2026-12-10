# Test set ground truth (scene02) - frozen on 10/12/2026

Written BEFORE any model prediction on the test images.
It must not be changed after seeing results.

Source: Roboflow labels drawn by the student, checked by eye
against the 4 phone photos.

| Image | Coins (millimes) | Total (millimes) |
|---|---|---|
| IMG20261203230202 | 10, 20, 50, 100, 200, 500, 1000, 2000 | 3880 |
| IMG20261203230216 | 10, 20, 50, 100, 200, 500, 1000, 2000 | 3880 |
| IMG20261203230226 | 10, 20, 50, 100, 200, 500, 1000, 2000 | 3880 |
| IMG20261203230234 | 10, 20, 50, 100, 200, 500, 1000, 2000 | 3880 |
| Tunisia.jpg | 500, 1000, 5000 | 6500 |

Notes and limits:
- Only 5 test images, so metrics are indicative only.
- 4 of the 5 images are near-identical scenes (same coins, same table).
- Only Tunisia.jpg contains a 5 dinars: any 5 dinars result is anecdotal.
- Tunisia.jpg shows 6 coins, but only 3 are in the 9 classes and labeled.
  The 3 other coins are out of scope. The model may produce false
  positives on them.
- Tunisia.jpg comes from a different source and has a different look
  from the phone photos.