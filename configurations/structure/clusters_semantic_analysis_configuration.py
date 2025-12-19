from typing import Optional, List
from transformers import Qwen3VLForConditionalGeneration, AutoModelForCausalLM


class ClustersSemanticAnalysisConfiguration:
    def __init__(self):
        self.name_analysis = 'base'
        self.number_sample_per_cluster: int = 5
        self.class_model_trajectory_description = Qwen3VLForConditionalGeneration
        self.name_model_trajectory_description: str = 'Qwen/Qwen3-VL-2B-Instruct'
        self.instruction_trajectory_description: str = (
            "Analyze the two videos showing different situations of the same environment. "
            "For each situations, provide a comparison highlighting differences from the other situations. "
            "Use the following format: 'Situation 1: ...' and 'Situation 2: ...'."
        )
        self.class_model_summarize_description = Qwen3VLForConditionalGeneration    #AutoModelForCausalLM
        self.name_model_summarize_description: str = 'Qwen/Qwen3-VL-2B-Instruct'    #'Qwen/Qwen3-4B-Instruct-2507'
        self.instruction_summarize_description: str = (
            "Summarize the given descriptions of the same situation to clearly define what characterizes that situation."
        )
        self.keyword: str = 'Situation'
        self.description_environment: str = ''
        self.frames_per_video: int = 8
        self.max_new_token_text_description = 256
        self.max_new_token_summarize_description = 256
