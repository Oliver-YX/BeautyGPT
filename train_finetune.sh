##### train model

# ###########  multi-stage train ###### 
# ### phase 1 training:  background knowledge  ########
# llamafactory-cli train examples/train_lora/beautygpt_lora_phase1.yaml
# ### phase 1 merge:  background knowledge  ########
# llamafactory-cli export examples/merge_lora/beautygpt_phase1.yaml


#### phase 2 training: main task Long COT  ########
# llamafactory-cli train examples/train_lora/beautygpt_lora_phase2.yaml
### phase 2 merge:  main task  ########
# llamafactory-cli export examples/merge_lora/beautygpt_phase2.yaml


# #### phase 3 training: align  ########
# llamafactory-cli train examples/train_lora/beautygpt_lora_phase3.yaml
# #### phase 3 merge:  align      ########
llamafactory-cli export examples/merge_lora/beautygpt_phase3.yaml
