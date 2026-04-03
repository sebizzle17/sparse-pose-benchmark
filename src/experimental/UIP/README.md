
python modules/evaluate/evaluator.py --network UIP\
                    --ckpt_path data/processed/UIP/pretrained.pt\
                    --data_dir data/processed/UIP/ground_truth_datasets/HiddenDataset\
                    --eval_trans\
                    --normalize_uwb\
                    --add_guassian_noise\
                    --model_args_file config/model_args.json\
                    --eval_save_dir data/processed/UIP/evaluation_res/HiddenDataset