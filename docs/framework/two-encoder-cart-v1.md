# Two-encoder Direction 1 CART

The frozen teacher supplies its input and post-ReLU hidden layer input. Two
independent linear encoder blocks enter one shared ReLU with one bias, and an
affine head learns continuous final teacher logits. FIT-only RMS normalization
sets the units of the decoder-column norm penalty. The export contains the
required encoder blocks and, when needed, the frozen W1 prefix.

The versioned plan compares three learned modes and three raw feature modes.
Development probes select the coefficient on the designated tree validation
split. Five paired dictionary and CART seeds use full FIT. The depth and leaf
grids vary one cap at a time. A complete validation lock precedes TEST.
The short CPU and CUDA pilots measure resources for the staged jobs.

With the research environment active, register using
`PYTHONPATH=. python scripts/slurm/submit-two-encoder-cart.py register`.
Call the same script with `pilot RAW` to schedule the audit, pilots and the
dependent launcher. The resulting jobs publish to the central results index.

The eager timing protocol uses one CPU thread, 5 warmups and 25 timed calls
per batch at batches of 1, 32 and 256. Indexed affine counts include one
hidden-prefix evaluation per nonconstant path requiring it. Measured eager
latency and modeled indexed costs answer separate questions.
