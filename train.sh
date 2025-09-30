python gen_superopt_json_mca.py --ir ll --out train.jsonl --T 7 --K 3

python train.py --train train.jsonl --epochs 15 --batch_size 32