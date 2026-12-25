# Settings

For when the first go isn't right. Start with [the README](README.md).

## The cut-out

Your Mac finds the subject with Apple's Vision framework. Open `mask-used.png`. If it missed
something or took too much, fix it one of two ways, then run again with a settings file:
- paint the mask white where the ink should be, save it as `my-mask.png`, and add `"mask": "my-mask.png"`;
- or name a box where things the person wears join the sticker (a clip-on microphone, a strap):
  `"worn": [[480, 860, 860, 958]]`; or draw round what it took by mistake (a chair's arm, a bag) and leave it out:
  `"leave_out": [[[0, 1318], [174, 1351], [174, 1440], [0, 1440]]]`.

## Something in front

With a person in the photo, whatever they hold (a laptop, a cup) stays a photo in front of
the ink: that is `"front": "auto"`, and it is on by default when you pass a bare photo. For a ledge or a table edge,
give its corners: `"front_polygons": [[[0, 1500], [1080, 1500], [1080, 1920], [0, 1920]]]`. Or paint a mask and give
its path as `"front"`.

## All the settings

Instead of a photo, pass a JSON file. Every position is in pixels of a 1080 x 1920 frame.

```sh
.venv/bin/python manga_sticker.py make example/dog.json
```

| Field | What it does |
| --- | --- |
| `photo`, `out` | the photo and the folder for the exports |
| `mask`, `worn`, `leave_out`, `front`, `front_polygons` | above |
| `ink.subject` | `"person"` or `"pet"` (fur and things); chosen for you if left out |
| `ink.dot_pitch` | size of the dots on clothes (8; 5.6 is finer). It moves to the nearest size that sits on the pixel grid, so no tartan shows |
| `ink.tones` | `2` lays two flat sheets of dots on cloth, as print manga does, in place of the photo's gradient |
| `ink.no_black` | closed shapes of cloth that stay in dots: a shadow that reads as a drip |
| `ink.cloth` | closed shapes that are cloth whatever their colour: grey or dark denim gets dots and folds, not hair strokes |
| `ink.smooth` | takes grain and weave out of everything but the face before drawing, and keeps solid black for the folds (38 is a good start) |
| `ink.edge` | width of the paper edge (15) |
| `ink.detail` | boxes drawn a second time at full size: a hand on a prop, a pet's head |
| `ink.erase` | closed shapes where nothing is drawn, like a rubber: stray marks on a white chest |
| `ink.gaps` | lines along which no fur tone is drawn, to part a leg from a flank |
| `title` | the carousel's title card: `at` (its top left corner) and `size` (`[780, 287]` is theirs; the width scales it), or `quad`, four corners to lay it on a screen or a sign; `over` lays it across the figure; the words are `tag`, `small`, `big`, `mark` (the word with yellow behind it) and `sub` |
| `chips` | small labels: `text`, `left` or `right`, `top`, and `star` or `arrow` after the words |
| `doodles` | `sun`, `heart`, `sparkle` or `ticks`, each with `x`, `y`, `size`, `rot` |
| `keep_clear` | a box no word or doodle may touch, for a head Vision has no face for (a pet's) |
| `private_box` | a box that must end up fully covered, such as a screen with someone else's page on it |

## A worked example: a face, a jumper and a big smile

`example/leaves.jpg` is a photo of a woman in a blue jumper under autumn trees
([Unsplash](https://unsplash.com/photos/girl-wearing-blue-crew-neck-sweater-standing-near-the-tree-during-daytime-6G2G6_rq-B0), free to use and change).

```sh
.venv/bin/python manga_sticker.py make example/leaves.jpg        # everything automatic
```

Open `example/leaves-ink/phone.jpg`. The cut-out is right and so are her eyes, but the jumper is ragged, because its shadows were taken
for hair, and the smile has a line round every tooth. `example/leaves.json` draws a shape round the jumper, takes the wool's grain out,
lays two flat tones of dots on it, rubs out the teeth, and keeps the black out of four places where a shadow read as a drip:

```json
{
 "photo": "example/leaves.jpg",
 "out": "example/leaves-fixed",
 "front": "auto",
 "ink": {
  "smooth": 38,
  "black": 0.17,
  "tones": 2,
  "cloth": [[[0, 380], [545, 380], [440, 640], [440, 1085], [860, 1335], [1080, 1420], [1080, 1920], [0, 1920]]],
  "erase": [[[592, 972], [625, 976], [660, 978], [700, 974], [726, 972], [712, 994], [662, 1004], [612, 996]], [[608, 954], [653, 952], [652, 959], [677, 968], [678, 978], [670, 977], [637, 973], [623, 972], [608, 971]], [[593, 1000], [607, 1004], [617, 1011], [643, 1015], [660, 1014], [677, 1011], [697, 1006], [707, 1006], [701, 1016], [684, 1025], [670, 1040], [637, 1043], [615, 1038], [610, 1027], [598, 1013]]],
  "no_black": [[[0, 640], [85, 640], [95, 900], [112, 1290], [165, 1430], [165, 1920], [0, 1920]], [[470, 1140], [590, 1140], [590, 1500], [470, 1500]], [[985, 1410], [1080, 1410], [1080, 1920], [500, 1920], [500, 1850], [985, 1850]], [[245, 915], [285, 915], [285, 980], [245, 980]]]
 }
}
```

```sh
.venv/bin/python manga_sticker.py make example/leaves.json       # the corrected run, in example/leaves-fixed/
.venv/bin/python manga_sticker.py make example/leaves-cover.json # the same picture finished, with a label and doodles
```

A bare photo gets the defaults (dots 8, no `worn` boxes, no words). Anything else goes in a settings file.

## The checks

`make` ends by checking its own exports and writes the result to `check.log`. `check` runs them again.

- The master is 9:16 at 1440 x 2560 and lossless.
- Every pixel outside the sticker, its shadow, the title, the chips and the doodles is the photo's own, bit for bit.
- No word or doodle touches a face.
- The subject is ink on paper: almost no grey more than two pixels from a line's edge.
- The title is read back by Apple's text reader at phone size and at grid size.
- A private box is fully covered.
- The photo file itself was not written to.

A missing photo, a photo that isn't 9:16 or a mask that doesn't belong to the photo stops the run before anything is written.
