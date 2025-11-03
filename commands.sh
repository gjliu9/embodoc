
## BAAI
python ingest_isaaclab.py --base-url http://localhost:8090 --out-dir ./rag_isaaclab3 --embed-config embed_config.json
python ingest_isaaclab.py --base-url http://localhost:8080/docs.isaacsim.omniverse.nvidia.com/latest/ --out-dir ./rag_isaacsim3 --embed-config embed_config.json
python ingest_isaaclab.py --base-url http://localhost:8080/docs.isaacsim.omniverse.nvidia.com/latest/py/ --out-dir ./rag_isaacsim_api3 --embed-config embed_config.json
python batch_rag_eval.py --retrieval-groups retrieval_groups.json --top-k 4


## E5
python ingest_isaaclab.py --base-url http://localhost:8090 --out-dir ./rag_isaaclab_e5 --embed-config embed_config_e5.json
python ingest_isaaclab.py --base-url http://localhost:8080/docs.isaacsim.omniverse.nvidia.com/latest/ --out-dir ./rag_isaacsim_e5 --embed-config embed_config_e5.json
python ingest_isaaclab.py --base-url http://localhost:8080/docs.isaacsim.omniverse.nvidia.com/latest/py/ --out-dir ./rag_isaacsim_api_e5 --embed-config embed_config_e5.json
python batch_rag_eval.py --retrieval-groups retrieval_groups_e5.json --top-k 4 --exp_name test_isaaclab_e5 --embed-config embed_config_e5.json