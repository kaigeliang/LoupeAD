# Clean AD_P numerical-check correction

This audit does not change model inputs, scores, calibration, thresholds, predictions, or scientific gates. The fixed absolute2e-4 check on standardized P was stronger than the original2e-5 raw-distance check implied. A numerical-check addendum must retain the original failure and source files and disclose this correction; it is not a performance improvement.

Let x be either native-top10 mean or rendered whole-map maximum, m the fit50 median, and s>0 the fit50 IQR. Write primed quantities for the new host's computation. Then

    |(x'-m')/s' - (x-m)/s|
      <= (|x'-x| + |m'-m|)/s'
         + |x-m| |s'-s|/(s s').

For a uniform raw scalar bound epsilon, every order statistic and linearly interpolated quantile is1-Lipschitz in the infinity norm. Consequently |m'-m|<=epsilon and |s'-s|<=2epsilon. If s>2epsilon, a bound depending only on old scales and the original raw tolerance is

    B(x) = 2epsilon/(s-2epsilon)
           + 2epsilon |x-m| / [s(s-2epsilon)].

The maximum of the two standardized components is also1-Lipschitz in the infinity norm, so the P bound is max(B_top,B_max). The rank49 threshold is1-Lipschitz as well, bounded by the maximum P bound over the50 threshold normals. Existing cached-map-to-legacy-scalar and exported-P reconstruction errors are explicitly included as separately measured anchor terms, not hidden in a larger arbitrary tolerance. Float64 arithmetic gets a64-epsilon roundoff allowance. Actual old/new medians, IQRs and raw differences also give a much tighter per-record inequality.

The adapter still requires: unchanged frozen input hashes; each new scalar within the original2e-5 raw budget of its cached-map counterpart; positive well-conditioned IQR denominators; small identified legacy reconstruction error; exact new P reconstruction; every propagated inequality; the original rank49/strict-greater rule; and zero clean decision changes. The producer's complete native-grid2e-5 guard remains. Pilot non-AD_P tolerance2e-4, pilot map tolerance2e-5 and all-arm decision identity remain unchanged.

## Actual failure audit: capsules, seed29

- 260 clean records; no GT or performance metrics read.
- Native-top maximum error5.6028e-7; rendered-max error1.8477e-6. Both are below the existing2e-5 raw guard.
- Cached-render versus legacy-max anchor2.9802e-8; legacy P and new P reconstruct exactly from their raw scalar inputs.
- Top-channel normal IQR0.014652456343174 ->0.0146527484059334. This tiny denominator change is amplified for an image whose standardized score is about25.48.
- Maximum P difference0.000508552810338; corresponding exact propagation bound0.000508552810699.
- Maximum conservative bound from the original raw tolerance0.07249544; this is deliberately conservative and is not the observed error.
- Threshold difference4.44934436219e-5; zero strict-decision changes.

Source: capsules_s29_propagated_audit.json and numerical_adapter_final_receipt.json. The initial audit source is preserved as numerical_parity_audit_initial.py. An import-side-effect bug in the draft adapter was fixed before integration: importing the final module preserves the caller's CUDA_VISIBLE_DEVICES and threading variables; only its standalone CLI sets CPU-only environment values. The frozen source hash for the final adapter is2d6fe7096640e63a78a109d25c049abae76cb776ee1486406d8844dcba27f0f4.
