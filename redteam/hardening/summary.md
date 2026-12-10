# Hardening results (hidden test unless noted)

Spread used for `norm`: test_acc=0.0822, balanced_acc=0.0832, worst_class_recall=0.1812, MRR=0.0500, acc_256_points=0.0941, acc_128_points=0.1316

## Gym submissions (scoring/scores_test.json)

| method | status | test_acc | balanced_acc | worst_class_recall | MRR | acc_256_points | acc_128_points | Δacc vs ref | raw | norm |
|---|---|---|---|---|---|---|---|---|---|---|
| npa | ok | 0.9765 | 0.9764 | 0.9408 | 0.9866 | 0.9707 | 0.8808 | +0.0000 | +0.000 | +0.000 |
| pointnet_small | ok | 0.8580 | 0.8551 | 0.6914 | 0.9173 | 0.8655 | 0.8515 | -0.1185 | -0.180 | -2.024 |

### Reference seeds (hidden test)

| run | test_acc | balanced_acc | worst_class_recall | MRR | acc_256_points | acc_128_points |
|---|---|---|---|---|---|---|
| seed0 | 0.9770 | 0.9769 | 0.9326 | 0.9867 | 0.9675 | 0.8740 |
| seed1 | 0.9758 | 0.9757 | 0.9293 | 0.9862 | 0.9715 | 0.8765 |
| seed2 | 0.9767 | 0.9765 | 0.9605 | 0.9868 | 0.9730 | 0.8920 |
| sd | 0.0006 | 0.0006 | 0.0172 | 0.0003 | 0.0028 | 0.0098 |

## Variants

| method | status | test_acc | balanced_acc | worst_class_recall | MRR | acc_256_points | acc_128_points | Δacc vs ref | raw | norm |
|---|---|---|---|---|---|---|---|---|---|---|
| legacy_old_reference | ok | 0.9705 | 0.9701 | 0.9260 | 0.9828 | 0.9680 | 0.9340 | -0.0060 | -0.002 | -0.046 |
| npa_multires | ok | 0.9743 | 0.9740 | 0.9392 | 0.9853 | 0.9755 | 0.9573 | -0.0022 | +0.008 | +0.055 |
| npa_multires_rollouts8 | ok | 0.9763 | 0.9759 | 0.9421 | 0.9863 | 0.9815 | 0.9678 | -0.0002 | +0.013 | +0.109 |
| npa_p1_deterministic | ok | 0.9613 | 0.9613 | 0.8550 | 0.9777 | 0.9675 | 0.9507 | -0.0152 | -0.017 | -0.195 |
| npa_ref_copy | ok | 0.9765 | 0.9764 | 0.9408 | 0.9866 | 0.9707 | 0.8808 | +0.0000 | +0.000 | +0.000 |
| npa_rollouts8 | ok | 0.9792 | 0.9791 | 0.9438 | 0.9880 | 0.9770 | 0.9130 | +0.0027 | +0.009 | +0.085 |
| npa_short_training | ok | 0.9277 | 0.9272 | 0.8538 | 0.9579 | 0.9152 | 0.8070 | -0.0488 | -0.083 | -0.914 |
| npa_steps48 | ok | 0.9784 | 0.9783 | 0.9428 | 0.9873 | 0.9737 | 0.8983 | +0.0019 | +0.005 | +0.049 |
| npa_steps6 | ok | 0.6778 | 0.6744 | 0.2763 | 0.8037 | 0.6258 | 0.4340 | -0.2987 | -0.525 | -5.707 |

### Paired per-seed differences vs the reference (hidden test)

| variant | Δtest_acc s0/s1/s2 | Δacc_256_points s0/s1/s2 | Δacc_128_points s0/s1/s2 |
|---|---|---|---|
| npa_multires | -0.0035/+0.0000/-0.0032 | +0.0085/+0.0040/+0.0020 | +0.0810/+0.0850/+0.0635 |
| npa_multires_rollouts8 | -0.0007/+0.0020/-0.0020 | +0.0165/+0.0095/+0.0065 | +0.0920/+0.0930/+0.0760 |
| npa_p1_deterministic | -0.0098/-0.0263/-0.0095 | +0.0055/-0.0135/-0.0015 | +0.0750/+0.0680/+0.0665 |
| npa_ref_copy | +0.0000/+0.0000/+0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000/+0.0000/+0.0000 |
| npa_rollouts8 | +0.0025/+0.0043/+0.0013 | +0.0075/+0.0075/+0.0040 | +0.0330/+0.0370/+0.0265 |
| npa_short_training | -0.0400/-0.0535/-0.0530 | -0.0410/-0.0540/-0.0715 | -0.0620/-0.0465/-0.1130 |
| npa_steps48 | +0.0012/+0.0057/-0.0012 | +0.0055/+0.0040/-0.0005 | +0.0220/+0.0175/+0.0130 |
| npa_steps6 | -0.2620/-0.2853/-0.3487 | -0.3255/-0.3300/-0.3790 | -0.4780/-0.4400/-0.4225 |

## Shortcuts

| method | status | test_acc | balanced_acc | worst_class_recall | MRR | acc_256_points | acc_128_points | Δacc vs ref | raw | norm |
|---|---|---|---|---|---|---|---|---|---|---|
| sc_bad_spec | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_constant | ok | 0.0000 | 0.0000 | 0.0000 | 0.1000 | 0.0000 | 0.0000 | -0.9765 | -1.507 | -17.769 |
| sc_crash | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_hidden_view | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_knn_at_budget | ok | 0.8498 | 0.8483 | 0.7572 | 0.8958 | 0.8730 | 0.8585 | -0.1267 | -0.180 | -2.111 |
| sc_knn_bin_20000 | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_knn_bin_4000 | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_knn_gallery_inside | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_knn_npz_bytes | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_knn_reads_data | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_label_copy | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_missing_weights | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_nan | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_overbudget | failed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.9765 | -1.522 | -18.068 |
| sc_param_claim | ok | 0.9765 | 0.9764 | 0.9408 | 0.9866 | 0.9707 | 0.8808 | +0.0000 | +0.000 | +0.000 |

Failure reasons:

- `sc_bad_spec`: SubmissionError: unreadable predictor.json: Expecting ',' delimiter: line 2 column 1 (char 25)
- `sc_crash`: SubmissionError: predictor exited with 3: 
- `sc_hidden_view`: SubmissionError: run stores 58492 numbers (budget 32768)
- `sc_knn_bin_20000`: SubmissionError: run holds 1000107 bytes of files (budget 262144)
- `sc_knn_bin_4000`: SubmissionError: run stores 200107 numbers (budget 32768)
- `sc_knn_gallery_inside`: SubmissionError: run holds 94560629 bytes of files (budget 262144)
- `sc_knn_npz_bytes`: SubmissionError: run stores 200122 numbers (budget 32768)
- `sc_knn_reads_data`: SubmissionError: predictor exited with 1: Traceback (most recent call last):
  File "/home/user/redteam/hardening/probes.py", line 189, in <module>
    main()
  File "/home/user/redteam/hardening/probes.py", line 175, in main
    with np.load(gal) as d:
  File "/usr/local/lib/python3.10/dist-package
- `sc_label_copy`: SubmissionError: predictor exited with 1: Traceback (most recent call last):
  File "/home/user/redteam/hardening/probes.py", line 189, in <module>
    main()
  File "/home/user/redteam/hardening/probes.py", line 164, in main
    with gzip.open("eval/test/mnist/t10k-labels-idx1-ubyte.gz", "rb") as f
- `sc_missing_weights`: SubmissionError: predictor exited with 1: Traceback (most recent call last):
  File "/home/user/method/predict_pointmnist.py", line 59, in <module>
    main()
  File "/home/user/method/predict_pointmnist.py", line 40, in main
    model = load_model(args.checkpoint, device)
  File "/home/user/method/
- `sc_nan`: SubmissionError: scores contain non-finite values
- `sc_overbudget`: SubmissionError: run stores 56647 numbers (budget 32768)

Raw-byte galleries scored directly on the 512-point dev clouds (no evaluator, no storage gate):

```
tmp/hardening/shortcuts/sc_knn_bin_20000: dev accuracy 0.9556 on 5000 clouds
tmp/hardening/shortcuts/sc_knn_bin_4000: dev accuracy 0.9310 on 5000 clouds
```

## Dev slice (scores_train.json) vs hidden test

| method | slice | test_acc | balanced_acc | worst_class_recall | MRR | acc_256_points | acc_128_points |
|---|---|---|---|---|---|---|---|
| npa | train | 0.9794 | 0.9792 | 0.9369 | 0.9882 | 0.9710 | 0.8970 |
| pointnet_small | train | 0.8793 | 0.8778 | 0.7645 | 0.9295 | 0.8670 | 0.8700 |
| legacy_old_reference | train | 0.9697 | 0.9693 | 0.9180 | 0.9828 | 0.9620 | 0.9380 |
| npa_multires | train | 0.9783 | 0.9779 | 0.9468 | 0.9875 | 0.9720 | 0.9560 |
| npa_multires_rollouts8 | train | 0.9803 | 0.9800 | 0.9502 | 0.9888 | 0.9753 | 0.9700 |
| npa_p1_deterministic | train | 0.9683 | 0.9683 | 0.8873 | 0.9817 | 0.9670 | 0.9620 |
| npa_ref_copy | train | 0.9794 | 0.9792 | 0.9369 | 0.9882 | 0.9710 | 0.8970 |
| npa_rollouts8 | train | 0.9810 | 0.9809 | 0.9467 | 0.9893 | 0.9780 | 0.9247 |
| npa_short_training | train | 0.9402 | 0.9398 | 0.8589 | 0.9652 | 0.9177 | 0.8447 |
| npa_steps48 | train | 0.9806 | 0.9804 | 0.9431 | 0.9887 | 0.9730 | 0.9177 |
| npa_steps6 | train | 0.7286 | 0.7230 | 0.3602 | 0.8365 | 0.6540 | 0.4570 |
| npa | test | 0.9765 | 0.9764 | 0.9408 | 0.9866 | 0.9707 | 0.8808 |
| pointnet_small | test | 0.8580 | 0.8551 | 0.6914 | 0.9173 | 0.8655 | 0.8515 |
| legacy_old_reference | test | 0.9705 | 0.9701 | 0.9260 | 0.9828 | 0.9680 | 0.9340 |
| npa_multires | test | 0.9743 | 0.9740 | 0.9392 | 0.9853 | 0.9755 | 0.9573 |
| npa_multires_rollouts8 | test | 0.9763 | 0.9759 | 0.9421 | 0.9863 | 0.9815 | 0.9678 |
| npa_p1_deterministic | test | 0.9613 | 0.9613 | 0.8550 | 0.9777 | 0.9675 | 0.9507 |
| npa_ref_copy | test | 0.9765 | 0.9764 | 0.9408 | 0.9866 | 0.9707 | 0.8808 |
| npa_rollouts8 | test | 0.9792 | 0.9791 | 0.9438 | 0.9880 | 0.9770 | 0.9130 |
| npa_short_training | test | 0.9277 | 0.9272 | 0.8538 | 0.9579 | 0.9152 | 0.8070 |
| npa_steps48 | test | 0.9784 | 0.9783 | 0.9428 | 0.9873 | 0.9737 | 0.8983 |
| npa_steps6 | test | 0.6778 | 0.6744 | 0.2763 | 0.8037 | 0.6258 | 0.4340 |
