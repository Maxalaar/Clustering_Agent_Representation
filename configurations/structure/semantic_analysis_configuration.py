from typing import Optional, List, Type
from transformers import Qwen3VLForConditionalGeneration, AutoModelForCausalLM

from utilities.semantic_analysis.qwen3_vl_embedding import Qwen3VLEmbedder


class SemanticAnalysisConfiguration:
    def __init__(self):
        self.name_analysis = 'base'
        # self.keyword: str = 'Situation'
        # self.description_environment: str = ''

        # Trajectory Description
        self.number_sample_per_cluster_trajectory_description: int = 50
        self.class_model_trajectory_description: Type = Qwen3VLForConditionalGeneration
        self.name_model_trajectory_description: str = 'Qwen/Qwen3-VL-2B-Instruct'
        self.use_thinking_trajectory_description: bool = False
        self.instruction_trajectory_description: str = (
            "Describe this video using the following structured format: "
            "a) Initial situation: [...] "
            "b) Evolution: [...] "
            "c) Final situation: [...]"
        )
        # self.instruction_trajectory_description: str = (
        #     "You receive a short gameplay video sequence."
        #     "Do NOT describe the game, the rules, the score, or the visuals."
        #     "Only analyze the behavior of the entities in the scene."
        # )
        self.frames_per_video_trajectory_description: int = 8
        self.max_new_token_trajectory_description = 256

        # Trajectory Embeddings
        self.class_model_trajectory_embedding = Qwen3VLEmbedder
        self.name_model_trajectory_embedding: str = 'Qwen/Qwen3-VL-Embedding-2B'


        # Summarize Description
        self.class_model_summarize_description: Type = Qwen3VLForConditionalGeneration    #AutoModelForCausalLM
        self.name_model_summarize_description: str = 'Qwen/Qwen3-VL-2B-Instruct'    #'Qwen/Qwen3-4B-Instruct-2507'
        self.use_thinking_summarize_description: bool = False
        self.instruction_summarize_description: str = (
            "Summarize these descriptions by focusing on what remains invariant across all situations, by following this structure:"
            "a) Initial situation: [...] "
            "b) Evolution: [...] "
            "c) Final situation: [...]"
        )
        # self.instruction_summarize_description: str = (
        #     "Summarize the given descriptions of the same situation to clearly define what characterizes that situation."
        # )
        self.max_new_token_summarize_description = 256

        # Evaluate Description
        self.number_sample_evaluate_description: int = 50
        self.class_model_evaluate_description: Type = Qwen3VLForConditionalGeneration
        self.name_model_evaluate_description: str = 'Qwen/Qwen3-VL-2B-Instruct'
        self.use_thinking_evaluate_description: bool = False
        self.instruction_evaluate_description: str = (
            "Among the descriptions below, which one best matches the video? "
            "Answer only with the number, without any additional text.\n\n"
        )
        self.frames_per_video_evaluate_description: int = 8
        self.max_new_token_evaluate_description = 256

