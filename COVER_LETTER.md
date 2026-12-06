# Cover Letter Draft

Dear Editor,

Please consider our manuscript, *"Beyond Random Masks: A Hash-Verified Benchmark for Meteorological Gap Filling Under Structured Sensor Outages at Eddy-Covariance Towers,"* for publication.

Half-hourly meteorological measurements at eddy-covariance towers frequently fail in contiguous multi-hour to multi-day blocks rather than isolated single timestamps. Evaluating imputation models under Missing Completely at Random (MCAR) masking therefore misleads method selection. Using deterministic chronological splits and SHA-256 hash-verified test masks across AmeriFlux towers, our study contributes:
- **(A) Rank Divergence:** Across 18 classical, statistical, and neural methods on three Tier-1 towers, rankings under random masking (S1) show weak or absent agreement with structured outages (S2--S4; Kendall $\tau = 0.0065$ for S1 vs. S2), whereas structured outage rankings agree strongly with each other ($\tau = 0.9739$ for S2 vs. S3).
- **(B) Adversarial Imputer Design Drivers:** Using ODA-GAIN as a controlled ablation reference across eight configurations and seven towers, gains over static GAIN derive from harmonic temporal context and a causal GRU backbone, whereas explicit elapsed-duration and co-missingness encodings offer no measurable benefit.
- **(C) Practitioner Decision Guide:** We provide an operational guide stratified by gap length and lookahead access, including a per-scenario validation-tuned blend of ODA-GAIN A4 and seasonal climatology.

Our core 18-method comparison covers three Tier-1 towers, while seven towers support the A4 versus A0-BCE contrast and Leave-One-Site-Out evaluation; we evaluate meteorological driver channels directly without flux propagation. All masks, split definitions, and analysis scripts are prepared for release alongside the public AmeriFlux data citations.

<!-- AUTHOR TO CONFIRM: This manuscript is original, has not been published previously, and is not under consideration elsewhere. -->

Sincerely,  
Ganeshvar K S, Nithin S, Abishek Arumugam, and Dr. Ayesha SK  
School of Computer Science and Engineering, Vellore Institute of Technology, Chennai, India
