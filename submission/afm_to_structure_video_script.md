# afm_to_structure: video script

Speaker notes of `afm_to_structure_slides.pptx`, one block per slide. Built from the deck by `scripts/make_12_slides.py`.

## Slide 1: From AFM images to molecular structures

We are Nishant, Ankit and Mikhail. Challenge 1.4 asks for the structures of unknown molecules from the Murchison meteorite, imaged with a CO-tip atomic force microscope. Our tool reads atoms and bonds from the images, lets AI agents propose molecules, and simulates and scores every proposal against the measurement.

*49 words*

## Slide 2: Many tip heights, no answer key

Each meteorite molecule was scanned at many tip heights. Mass spectrometry adds a list of possible formulas. The published structures were drawn by hand, and the authors call them potential structures, so there is no answer key.

*37 words*

## Slide 3: Read atoms and bonds from the images

Step one turns the image stack into a first guess. A published network, ASD-AFM, finds the atoms, and a bond-ridge map that we compute from all heights decides which atoms are bonded. On the reference molecule TOAT this finds every atom and 29 of 30 bonds.

*46 words*

## Slide 4: Agents propose, simulation decides

Step two is the agent loop. A design agent reads the images and proposes five molecules. For each one, code builds a 3D structure, relaxes it, simulates the AFM image and scores it against the measurement. A comparison agent lists the mismatches, and a review agent breeds the next generation: one edit, one crossover, one grow that adds one or two rings to the best core, and one jump to a new, larger ring skeleton.

*75 words*

## Slide 5: The score picks the true structure

The key result is the score. We simulate each candidate without point-charge electrostatics, because at these heights the measured contrast follows the rings and bonds. With that choice the true structure scores highest on all three reference molecules. And told only the elements of TOAT, the agents proposed the exact molecule in their first five seeds, and the score picked it.

*61 words*

## Slide 6: What works, what comes next

What works: the agents only write molecules, and physics decides which one wins. Bold jumps move the search where small edits stall: on meteorite M4 one generation of jumps lifted the best score from 0.60 to 0.64. No meteorite candidate is an identification yet. Next we run the reference molecules through all generations, test the score on more candidates, and hand the best cores to our team's hrafm-search. Thank you.

*70 words*

Total: 338 words, about 2.3 minutes at 150 words per minute.
