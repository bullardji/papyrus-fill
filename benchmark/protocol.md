# Evaluation plan, 28 December 2026

This is a local record of the choices made before looking at Papyrus Fill scores on the comparison set. It is not an external preregistration. The reference meshes and other methods’ published results are public. Development used 18 nested holes at six sites on PHerc0139 w031 and w037, along with qualitative checks on existing PHerc1447 gaps. Precomputed M7 scores are an input. No assumption is made that M7 has never seen related material.

## Primary test

Use all 28 PHerc0139 fill cases and both PHerc0211 fill cases published by [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9). Use the exact layouts, positions, known masks and scoring areas. Use every case regardless of difficulty. The CPU-only estimator has the same settings throughout, no prior draft and no pins. The input to the estimator contains only the known XYZ vertices, the hole mask and the aligned public M7 scores. Coordinates outside the known set are replaced by -1. Scoring sees the complete reference in a separate step.

Report the equal-case mean of the upstream point-to-triangle normal-error score, on a 0–100 scale. Report PHerc0139 and PHerc0211 separately, with size groups. For PHerc0139 give descriptive paired bootstrap intervals by location (winding and location ID, 12 clusters, 10,000 draws, seed 261228). Several masks share a center. Do not pool the targets as independent samples or interpret the results as generalization to all scrolls. Include the half-spacing or uncovered rate and count cases where it exceeds 10%. That rate is an error proxy. Only human review can establish sheet identity.

Score all proposals, including flagged ones, and report export holds separately, with a second score treating a withheld draft as zero credit. Inspect the highest-priority tenth of each hole versus the rest using the half-spacing error proxy. No approval is implied. Timings start with a masked mesh and cached volume chunks, include geometry, profile sampling, fitting and reinsertion, and exclude download, review, file I/O outside the volume cache and scoring.

## Comparisons

Run the same bending initializer alone. Run Volume Cartographer's optional Ceres inpaint routine at its upstream defaults. Include published measurements for the thin plate, GrowPatch, the recto solver, SurfNet, and GrowPatch plus SurfNet variants in the pinned results. Keep the base and fine-tuned models distinct. As a secondary test only, combine the CPU draft 50/50 with one unperturbed base SurfNet correction (one pass and one view, seed 21). Report both the raw correction and the blend. No per-case picking. This extra stage uses raw CT and a GPU. The Puffer pilot was used to pick the direction on the development sites.

## Inspection

Show the median-ranked PHerc0139 case (lower median by CPU score), a largest-size case, the lowest-scoring PHerc0139 case and both PHerc0211 cases. Show flattened CT and an XY section with the surface overlaid. Give the two biggest real enclosed gaps in the PHerc1447 survey with two cells of usable boundary context as qualitative examples. There is no reference answer for them. Natural gap inspection is separate from masked evaluation.
