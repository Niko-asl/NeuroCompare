# `train.py` options

Generated from `utils/cli.py` (`python scripts/train.py --help`). Any option can also be set in a YAML/JSON file passed with `--config`; see `configs/baseline.yaml`.

Accepted but not yet wired into training (setting them has no effect): `--test_time_augmentation`, `--tta_samples`, `--decision_margin`, `--tensorboard`, `--wandb*`, `--distributed`, `--world_size`, `--dist_url`. `--margin` is also inert: predictions are always p > 0.5 (kept for config compatibility).

```text
usage: python scripts/train.py [-h] [--config CONFIG]
                               [--save_config SAVE_CONFIG] [--print_config]
                               [--data DATA] [--base_dir BASE_DIR]
                               [--batch_size BATCH_SIZE] [--balanced_sampling]
                               [--resize D H W]
                               [--resize_method {trilinear,nearest}]
                               [--model {cnn,vit,hybrid,densenet,minit,cnn_minit}]
                               [--cnn_layers {2,3,4,5,6}]
                               [--cnn_base_filters CNN_BASE_FILTERS]
                               [--cnn_dropout CNN_DROPOUT]
                               [--densenet_type {121,169,201,264}]
                               [--densenet_growth_rate DENSENET_GROWTH_RATE]
                               [--densenet_dropout DENSENET_DROPOUT]
                               [--densenet_bn_size DENSENET_BN_SIZE]
                               [--vit_patch_size VIT_PATCH_SIZE]
                               [--vit_depth VIT_DEPTH] [--vit_heads VIT_HEADS]
                               [--vit_embed_dim VIT_EMBED_DIM]
                               [--vit_mlp_ratio VIT_MLP_RATIO]
                               [--vit_dropout VIT_DROPOUT]
                               [--minit_variant {nit,minit,mignit}]
                               [--minit_block_size MINIT_BLOCK_SIZE]
                               [--minit_patch_size MINIT_PATCH_SIZE]
                               [--minit_embed_dim MINIT_EMBED_DIM]
                               [--minit_depth MINIT_DEPTH]
                               [--minit_heads MINIT_HEADS]
                               [--minit_mlp_ratio MINIT_MLP_RATIO]
                               [--minit_dropout MINIT_DROPOUT]
                               [--minit_attn_dropout MINIT_ATTN_DROPOUT]
                               [--cnn_minit_target_size {64,80,96}]
                               [--cnn_minit_frontend_dropout CNN_MINIT_FRONTEND_DROPOUT]
                               [--cnn_minit_variant {nit,minit,mignit}]
                               [--cnn_minit_block_size CNN_MINIT_BLOCK_SIZE]
                               [--cnn_minit_patch_size CNN_MINIT_PATCH_SIZE]
                               [--cnn_minit_embed_dim CNN_MINIT_EMBED_DIM]
                               [--cnn_minit_depth CNN_MINIT_DEPTH]
                               [--cnn_minit_heads CNN_MINIT_HEADS]
                               [--cnn_minit_mlp_ratio CNN_MINIT_MLP_RATIO]
                               [--cnn_minit_dropout CNN_MINIT_DROPOUT]
                               [--cnn_minit_attn_dropout CNN_MINIT_ATTN_DROPOUT]
                               [--hybrid_feature_dim HYBRID_FEATURE_DIM]
                               [--hybrid_transformer_dim HYBRID_TRANSFORMER_DIM]
                               [--hybrid_num_heads HYBRID_NUM_HEADS]
                               [--hybrid_depth HYBRID_DEPTH]
                               [--hybrid_mlp_ratio HYBRID_MLP_RATIO]
                               [--hybrid_dropout HYBRID_DROPOUT]
                               [--epochs EPOCHS]
                               [--early_stopping EARLY_STOPPING]
                               [--monitor {auc,f1,balanced_acc}]
                               [--initial_freeze INITIAL_FREEZE]
                               [--margin MARGIN] [--grad_clip GRAD_CLIP]
                               [--warmup_epochs WARMUP_EPOCHS]
                               [--warmup_method {linear,exponential}]
                               [--monitor_gradients] [--track_parameters]
                               [--seed SEED] [--deterministic] [--dann]
                               [--dann_weight DANN_WEIGHT]
                               [--dann_conditional]
                               [--dann_hidden DANN_HIDDEN]
                               [--no_augmentation | --all_augmentation |
                               --augment {rotation,translation,scale,flip,deformation,noise,bias,ghosting,gamma,contrast,crop,cutout} [{rotation,translation,scale,flip,deformation,noise,bias,ghosting,gamma,contrast,crop,cutout} ...]]
                               [--aug_prob AUG_PROB]
                               [--rotation_angle ROTATION_ANGLE]
                               [--translation_voxels TRANSLATION_VOXELS]
                               [--scale_range SCALE_RANGE SCALE_RANGE]
                               [--noise_percent NOISE_PERCENT]
                               [--deformation_sigma DEFORMATION_SIGMA]
                               [--deformation_magnitude DEFORMATION_MAGNITUDE]
                               [--bias_coeff BIAS_COEFF]
                               [--ghosting_max GHOSTING_MAX]
                               [--gamma_range GAMMA_RANGE GAMMA_RANGE]
                               [--crop_size CROP_SIZE]
                               [--cutout_size_range CUTOUT_SIZE_RANGE CUTOUT_SIZE_RANGE]
                               [--lr LR] [--weight_decay WEIGHT_DECAY]
                               [--optimizer {adam,adamw,sgd}]
                               [--scheduler {plateau,cosine,step,none}]
                               [--plateau_factor PLATEAU_FACTOR]
                               [--plateau_patience PLATEAU_PATIENCE]
                               [--cosine_min_lr COSINE_MIN_LR]
                               [--step_size STEP_SIZE]
                               [--step_gamma STEP_GAMMA]
                               [--loss {ce,weighted_ce,focal,cb_focal,asymmetric,margin,bce_logits}]
                               [--class_weights] [--focal_gamma FOCAL_GAMMA]
                               [--focal_alpha FOCAL_ALPHA] [--beta BETA]
                               [--gamma_pos GAMMA_POS] [--gamma_neg GAMMA_NEG]
                               [--pos_margin POS_MARGIN]
                               [--neg_margin NEG_MARGIN]
                               [--pos_weight POS_WEIGHT]
                               [--eval_batch_size EVAL_BATCH_SIZE]
                               [--decision_margin DECISION_MARGIN]
                               [--save_predictions] [--export_features]
                               [--test_time_augmentation]
                               [--tta_samples TTA_SAMPLES] [--output OUTPUT]
                               [--exp_name EXP_NAME] [--save_freq SAVE_FREQ]
                               [--debug] [--verbose] [--tensorboard] [--wandb]
                               [--wandb_project WANDB_PROJECT]
                               [--wandb_entity WANDB_ENTITY] [--gpu GPU]
                               [--num_workers NUM_WORKERS] [--pin_memory]
                               [--mixed_precision] [--distributed]
                               [--world_size WORLD_SIZE] [--dist_url DIST_URL]

Argument Parser for the end to end Deep Learning MRI framework

options:
  -h, --help            show this help message and exit

Configuration File:
  --config CONFIG       Path to YAML/JSON configuration file (default: None)
  --save_config SAVE_CONFIG
                        Save current configuration to specified file (default:
                        None)
  --print_config        Print the current configuration and exit (default:
                        False)

Data Configuration:
  --data DATA           Path to dataset_splits.csv file (default: None)
  --base_dir BASE_DIR   Base directory for resolving file paths in CSV
                        (default: None)
  --batch_size BATCH_SIZE
                        Batch size for training and evaluation (default: 4)
  --balanced_sampling   Use balanced sampling for training batches (default:
                        False)
  --resize D H W        Resize all volumes to specified dimensions (e.g.,
                        --resize 64 64 64) (default: None)
  --resize_method {trilinear,nearest}
                        Interpolation method for resizing (default: trilinear)

Model Architecture:
  --model {cnn,vit,hybrid,densenet,minit,cnn_minit}
                        Model architecture to train (default: cnn)

CNN Architecture Options:
  --cnn_layers {2,3,4,5,6}
                        Number of residual blocks in CNN (2-6) (default: 3)
  --cnn_base_filters CNN_BASE_FILTERS
                        Number of base filters in CNN (default: 32)
  --cnn_dropout CNN_DROPOUT
                        Dropout rate for CNN (default: 0.5)

DenseNet Architecture Options:
  --densenet_type {121,169,201,264}
                        DenseNet architecture type (default: 264)
  --densenet_growth_rate DENSENET_GROWTH_RATE
                        Growth rate for DenseNet (default: 32)
  --densenet_dropout DENSENET_DROPOUT
                        Dropout rate for DenseNet (default: 0.0)
  --densenet_bn_size DENSENET_BN_SIZE
                        Bottleneck size multiplier for DenseNet (default: 4)

Vision Transformer Architecture Options:
  --vit_patch_size VIT_PATCH_SIZE
                        Patch size for Vision Transformer (default: 16)
  --vit_depth VIT_DEPTH
                        Number of transformer blocks (default: 12)
  --vit_heads VIT_HEADS
                        Number of attention heads (default: 12)
  --vit_embed_dim VIT_EMBED_DIM
                        Embedding dimension (default: 768)
  --vit_mlp_ratio VIT_MLP_RATIO
                        MLP ratio for transformer blocks (default: 4.0)
  --vit_dropout VIT_DROPOUT
                        Dropout rate for ViT (default: 0.1)

MINiT Architecture Options:
  --minit_variant {nit,minit,mignit}
                        MINiT model variant (default: minit)
  --minit_block_size MINIT_BLOCK_SIZE
                        Size of blocks for multiple instance learning
                        (default: 16)
  --minit_patch_size MINIT_PATCH_SIZE
                        Size of patches within blocks (4 for MINiT, 8 for NiT)
                        (default: 4)
  --minit_embed_dim MINIT_EMBED_DIM
                        Embedding dimension for MINiT (default: 256)
  --minit_depth MINIT_DEPTH
                        Number of transformer blocks (default: 6)
  --minit_heads MINIT_HEADS
                        Number of attention heads (default: 8)
  --minit_mlp_ratio MINIT_MLP_RATIO
                        MLP ratio for transformer blocks (default: 1.2)
  --minit_dropout MINIT_DROPOUT
                        Dropout rate for MINiT (default: 0.125)
  --minit_attn_dropout MINIT_ATTN_DROPOUT
                        Attention dropout rate for MINiT (default: 0.125)

CNN-MINiT Hybrid Options:
  --cnn_minit_target_size {64,80,96}
                        Target size for CNN downsampling before MINiT
                        (default: 64)
  --cnn_minit_frontend_dropout CNN_MINIT_FRONTEND_DROPOUT
                        Dropout rate for CNN frontend in hybrid model
                        (default: 0.3)
  --cnn_minit_variant {nit,minit,mignit}
                        MINiT variant to use as backend for hybrid model
                        (default: minit)
  --cnn_minit_block_size CNN_MINIT_BLOCK_SIZE
                        Block size for MINiT backend in hybrid model (default:
                        16)
  --cnn_minit_patch_size CNN_MINIT_PATCH_SIZE
                        Patch size for MINiT backend in hybrid model (default:
                        4)
  --cnn_minit_embed_dim CNN_MINIT_EMBED_DIM
                        Embedding dimension for MINiT backend in hybrid model
                        (default: 256)
  --cnn_minit_depth CNN_MINIT_DEPTH
                        Number of transformer blocks in MINiT backend
                        (default: 6)
  --cnn_minit_heads CNN_MINIT_HEADS
                        Number of attention heads in MINiT backend (default:
                        8)
  --cnn_minit_mlp_ratio CNN_MINIT_MLP_RATIO
                        MLP ratio for MINiT backend transformer blocks
                        (default: 1.2)
  --cnn_minit_dropout CNN_MINIT_DROPOUT
                        Dropout rate for MINiT backend in hybrid model
                        (default: 0.125)
  --cnn_minit_attn_dropout CNN_MINIT_ATTN_DROPOUT
                        Attention dropout rate for MINiT backend in hybrid
                        model (default: 0.125)

Hybrid Model Architecture Options:
  --hybrid_feature_dim HYBRID_FEATURE_DIM
                        Feature dimension for hybrid model (default: 256)
  --hybrid_transformer_dim HYBRID_TRANSFORMER_DIM
                        Transformer dimension for hybrid model (default: 256)
  --hybrid_num_heads HYBRID_NUM_HEADS
                        Number of attention heads for hybrid model (default:
                        8)
  --hybrid_depth HYBRID_DEPTH
                        Number of transformer blocks for hybrid model
                        (default: 4)
  --hybrid_mlp_ratio HYBRID_MLP_RATIO
                        MLP ratio for hybrid model (default: 4.0)
  --hybrid_dropout HYBRID_DROPOUT
                        Dropout rate for hybrid model (default: 0.1)

Training Configuration:
  --epochs EPOCHS       Number of epochs to train (default: 50)
  --early_stopping EARLY_STOPPING
                        Number of epochs to wait for improvement before early
                        stopping (default: 15)
  --monitor {auc,f1,balanced_acc}
                        Metric to monitor for early stopping and model
                        selection (default: balanced_acc)
  --initial_freeze INITIAL_FREEZE
                        Number of epochs to freeze feature extractor initially
                        (default: 0)
  --margin MARGIN       Decision margin for predictions (0.5 ± margin)
                        (default: 0.0)
  --grad_clip GRAD_CLIP
                        Max norm for gradient clipping (0 to disable)
                        (default: 1.0)
  --warmup_epochs WARMUP_EPOCHS
                        Number of epochs for learning rate warmup (default: 0)
  --warmup_method {linear,exponential}
                        Warmup scale method (linear or exponential) (default:
                        linear)
  --monitor_gradients   Enable gradient monitoring during training (default:
                        False)
  --track_parameters    Track model parameters during training (default:
                        False)
  --seed SEED           Seed for weight init, augmentation and sampling
                        (default: 42)
  --deterministic       Deterministic cuDNN kernels (slower for 3D
                        convolutions) (default: False)

Cohort-adversarial training (DANN):
  --dann                Add a gradient-reversal cohort classifier on the
                        penultimate features (cnn, densenet, vit, hybrid).
                        Cohorts come from the training split. (default: False)
  --dann_weight DANN_WEIGHT
                        Maximum gradient-reversal weight (ramped from 0 over
                        training) (default: 1.0)
  --dann_conditional    One cohort classifier per diagnostic class, so cohort
                        information is removed within AD and within controls
                        rather than across them (default: False)
  --dann_hidden DANN_HIDDEN
                        Hidden width of the cohort classifier (default: 256)

Data Augmentation:
  --no_augmentation     Disable all data augmentation (default: False)
  --all_augmentation    Enable all data augmentations (default: False)
  --augment {rotation,translation,scale,flip,deformation,noise,bias,ghosting,gamma,contrast,crop,cutout} [{rotation,translation,scale,flip,deformation,noise,bias,ghosting,gamma,contrast,crop,cutout} ...]
                        List of specific augmentations to apply (default:
                        None)
  --aug_prob AUG_PROB   Probability of applying each augmentation (default:
                        0.5)
  --rotation_angle ROTATION_ANGLE
                        Maximum rotation angle in degrees (default: 10)
  --translation_voxels TRANSLATION_VOXELS
                        Maximum translation in voxels (default: 5)
  --scale_range SCALE_RANGE SCALE_RANGE
                        Range for random scaling (min max) (default: [0.9,
                        1.1])
  --noise_percent NOISE_PERCENT
                        Noise standard deviation as percent of max intensity
                        (default: 0.03)
  --deformation_sigma DEFORMATION_SIGMA
                        Elastic deformation sigma parameter (default: 3)
  --deformation_magnitude DEFORMATION_MAGNITUDE
                        Elastic deformation magnitude parameter (default: 10)
  --bias_coeff BIAS_COEFF
                        Bias field coefficient (default: 0.5)
  --ghosting_max GHOSTING_MAX
                        Maximum number of ghost artifacts (default: 3)
  --gamma_range GAMMA_RANGE GAMMA_RANGE
                        Range for random gamma correction (min max) (default:
                        [0.7, 1.5])
  --crop_size CROP_SIZE
                        Size of random crop in voxels (default: 80)
  --cutout_size_range CUTOUT_SIZE_RANGE CUTOUT_SIZE_RANGE
                        Size range for cutout in voxels (min max) (default:
                        [20, 40])

Optimization Configuration:
  --lr LR               Learning rate (default: 0.0001)
  --weight_decay WEIGHT_DECAY
                        Weight decay (L2 regularization) (default: 0.0001)
  --optimizer {adam,adamw,sgd}
                        Optimizer type (default: adamw)
  --scheduler {plateau,cosine,step,none}
                        Learning rate scheduler (default: plateau)
  --plateau_factor PLATEAU_FACTOR
                        Factor to reduce LR by on plateau (default: 0.5)
  --plateau_patience PLATEAU_PATIENCE
                        Patience for plateau scheduler (default: 7)
  --cosine_min_lr COSINE_MIN_LR
                        Minimum LR for cosine scheduler (default: 1e-06)
  --step_size STEP_SIZE
                        Step size for StepLR scheduler (default: 30)
  --step_gamma STEP_GAMMA
                        Gamma for StepLR scheduler (default: 0.1)

Loss Function Configuration:
  --loss {ce,weighted_ce,focal,cb_focal,asymmetric,margin,bce_logits}
                        Loss function type (default: weighted_ce)
  --class_weights       Use class weights for loss function to handle
                        imbalance (default: False)
  --focal_gamma FOCAL_GAMMA
                        Gamma parameter for focal loss (default: 2.0)
  --focal_alpha FOCAL_ALPHA
                        Alpha parameter for focal loss (default: 0.25)
  --beta BETA           Beta parameter for class-balanced weighting (default:
                        0.9999)
  --gamma_pos GAMMA_POS
                        Focusing parameter for positive examples in asymmetric
                        loss (default: 1.0)
  --gamma_neg GAMMA_NEG
                        Focusing parameter for negative examples in asymmetric
                        loss (default: 4.0)
  --pos_margin POS_MARGIN
                        Margin for positive class predictions (default: 0.5)
  --neg_margin NEG_MARGIN
                        Margin for negative class predictions (default: 0.5)
  --pos_weight POS_WEIGHT
                        Weight for positive class predictions (default: 2.0)

Evaluation Configuration:
  --eval_batch_size EVAL_BATCH_SIZE
                        Batch size for evaluation (default: 4)
  --decision_margin DECISION_MARGIN
                        Decision margin for evaluation predictions (default:
                        0.0)
  --save_predictions    Save individual predictions for analysis (default:
                        False)
  --export_features     Save penultimate features (.npy, row-aligned with the
                        predictions CSVs) for every split (default: False)
  --test_time_augmentation
                        Use test-time augmentation (default: False)
  --tta_samples TTA_SAMPLES
                        Number of augmented samples for test-time augmentation
                        (default: 5)

Logging and Output:
  --output OUTPUT       Output directory (default: output)
  --exp_name EXP_NAME   Experiment name (defaults to {model_type}_{timestamp})
                        (default: None)
  --save_freq SAVE_FREQ
                        Save checkpoint every N epochs (0 for best only)
                        (default: 0)
  --debug               Enable debug mode with extra logging (default: False)
  --verbose             Enable verbose output (default: False)
  --tensorboard         Enable TensorBoard logging (default: False)
  --wandb               Enable Weights & Biases logging (default: False)
  --wandb_project WANDB_PROJECT
                        Weights & Biases project name (default: alzheimers-
                        mri)
  --wandb_entity WANDB_ENTITY
                        Weights & Biases entity name (default: None)

Hardware Configuration:
  --gpu GPU             GPU ID to use (-1 for CPU) (default: 0)
  --num_workers NUM_WORKERS
                        Number of data loading workers (default: 4)
  --pin_memory          Use pin memory for faster data transfer to GPU
                        (default: False)
  --mixed_precision     Use mixed precision training (FP16) (default: False)
  --distributed         Enable distributed training (default: False)
  --world_size WORLD_SIZE
                        Number of processes for distributed training (default:
                        1)
  --dist_url DIST_URL   URL for distributed training (default: env://)
```
