"""
BookMind — Modular Generation Backend Interface
Decouples retrieval from answer generation. Supports:
- Qwen3 4B via local Ollama (active default backend)
- Custom BookMind SLM (prepared for independently trained Transformer)
"""

import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ollama
import torch
from tokenizers import Tokenizer

from config import (
    BASE_DIR,
    CUSTOM_SLM_CONFIG,
    DETAILED_GENERATION_OPTIONS,
    GENERATION_BACKEND,
    GENERATION_OPTIONS,
    LLM_MODEL,
)

# Ensure models directory is in sys.path and slm_model is registered for pickle unpickling
MODELS_DIR = BASE_DIR / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))
import slm_model
from slm_model import BookMindTransformer, SLMConfig

def clean_model_output(raw_text: str) -> str:
    """
    Cleans raw model outputs: strips thinking tags, trailing internal reflections,
    prefill echoes, and deduplicates identical repeated paragraphs.
    """
    if not raw_text:
        return ""

    text = raw_text.strip()

    # If thinking tags present, extract real content
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if "<think>" in text:
        text = text.split("<think>")[0].strip()

    # Cut off post-answer self-reflections that Qwen sometimes appends
    reflection_markers = [
        "\nWait,",
        "\nwait,",
        "\nuser\n",
        "\nOkay, the user",
        "\nLet me think",
        "\nLet me recall",
        "\nLet me check",
        "\nI need to check",
        "\nI should check",
    ]
    for marker in reflection_markers:
        if marker in text:
            text = text.split(marker)[0].strip()

    # Strip prefill echo like 'Answer:\n' or '### Detailed Academic Breakdown:\n'
    if text.startswith("Answer:"):
        text = text[len("Answer:"):].strip()
    if text.startswith("### Detailed Academic Breakdown:"):
        text = text[len("### Detailed Academic Breakdown:"):].strip()

    # Deduplicate repeated sentences or paragraphs if generated
    paragraphs = []
    seen_paras = set()
    for p in text.split("\n\n"):
        p_clean = p.strip()
        if p_clean.startswith("Answer:"):
            p_clean = p_clean[len("Answer:"):].strip()
        if p_clean.startswith("(Word count:") or p_clean.startswith("(word count:"):
            continue
        if p_clean and p_clean.lower() not in seen_paras:
            seen_paras.add(p_clean.lower())
            paragraphs.append(p_clean)

    cleaned = "\n\n".join(paragraphs).strip()
    return cleaned or text


class BaseGenerationBackend(ABC):
    """Abstract base class for BookMind generation backends."""

    @abstractmethod
    def generate(
        self,
        question: str,
        context_text: str,
        citations: List[str],
        intent: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        """
        Generates a concise, directly relevant answer grounded strictly in textbook context.

        Args:
            question: The user query.
            context_text: Formatted string of retrieved passages.
            citations: List of citation strings corresponding to retrieved passages.
            intent: Query intent classification dictionary.

        Returns:
            Tuple[str, bool]: (generated_answer_text, error_flag)
        """
        pass

    @abstractmethod
    def generate_detailed(
        self,
        question: str,
        context_text: str,
        citations: Optional[List[str]] = None,
    ) -> Tuple[str, bool]:
        """
        Generates an in-depth academic breakdown with mechanisms, examples, and tradeoffs.

        Returns:
            Tuple[str, bool]: (detailed_answer_text, error_flag)
        """
        pass


class QwenOllamaBackend(BaseGenerationBackend):
    """
    Active Generation Backend: Local Qwen3 4B via Ollama.
    Optimized for rapid 1-3s responses on Apple Silicon M2 via thinking-mode bypass
    and question-specific concise prompting.
    """

    def __init__(self, model_name: str = LLM_MODEL, options: Optional[Dict[str, Any]] = None):
        self.model_name = model_name
        self.options = options or GENERATION_OPTIONS

    def _build_concise_prompts(
        self,
        question: str,
        context_text: str,
        intent: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        intent = intent or {}
        intent_type = intent.get("intent_type", "general")

        specific_guideline = ""
        if intent_type == "definition":
            specific_guideline = "Provide a direct, precise definition and 2-3 essential characteristics."
        elif intent_type == "comparison":
            specific_guideline = "Provide a clean markdown table or structured points clearly contrasting their definitions, roles, and characteristics."
        elif intent_type == "advantages_disadvantages":
            specific_guideline = "Provide separate concise bullet points for Advantages and Disadvantages."
        elif intent_type == "process":
            specific_guideline = "Explain the sequence of steps/phases in chronological order using numbered points."
        elif intent_type == "example":
            specific_guideline = "Provide a concrete textbook example illustrating the requested concept."
        elif intent_type == "diagram":
            specific_guideline = "Explain the diagram elements, notation symbols, and conventions described in the textbook."
        else:
            specific_guideline = "Answer the question directly, focusing strictly on essential points."

        system_prompt = (
            "You are BookMind, an expert, strictly grounded academic AI textbook companion for "
            "'Object-Oriented Modeling and Design with UML' (Second Edition) by Michael Blaha and James Rumbaugh.\n\n"
            "Strict Guidelines for Default Concise Answers:\n"
            f"1. {specific_guideline}\n"
            "2. Aim for a concise, high-value response (approximately 50–120 words for standard queries).\n"
            "3. Ground all statements strictly in the Reference Textbook Passages. Do NOT fabricate information.\n"
            "4. Avoid generic introductions (e.g., 'In this chapter', 'Based on the provided text') and conclusions.\n"
            "5. If comparing multiple concepts, use a compact markdown table.\n"
            "6. Conclude with exact source citations in the format:\n"
            "Sources:\n"
            "- Chapter X: Title, Section Y.Z, Page(s) N-M"
        )

        user_prompt = (
            "Reference Textbook Passages:\n"
            "============================\n"
            f"{context_text}\n"
            "============================\n\n"
            "User Question:\n"
            f"{question}\n\n"
            "Concise Answer (grounded strictly in the textbook passages):"
        )
        return system_prompt, user_prompt

    def generate(
        self,
        question: str,
        context_text: str,
        citations: List[str],
        intent: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        system_prompt, user_prompt = self._build_concise_prompts(question, context_text, intent)

        opts = dict(self.options)
        if "stop" not in opts:
            opts["stop"] = ["<think>"]

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": "Answer:\n"},
                ],
                options=opts,
            )
            raw_text = response["message"]["content"].strip()
            # If content was constrained inside thinking buffer, safely extract answer
            if not raw_text and response["message"].get("thinking"):
                raw_text = response["message"]["thinking"].strip()

            clean_text = clean_model_output(raw_text)
            return clean_text, False
        except Exception as e:
            error_msg = (
                f"Ollama Connection Error: Could not connect to the local Ollama service ({str(e)}).\n\n"
                "Please verify that Ollama is running on your Mac. You can start it in Terminal with:\n"
                "`ollama serve`"
            )
            return error_msg, True

    def generate_detailed(
        self,
        question: str,
        context_text: str,
        citations: Optional[List[str]] = None,
    ) -> Tuple[str, bool]:
        """Generates an in-depth, structured academic explanation on-demand."""
        system_prompt = (
            "You are BookMind, an expert academic AI textbook companion for "
            "'Object-Oriented Modeling and Design with UML' (Second Edition).\n\n"
            "Instructions for Detailed Academic Breakdown:\n"
            "Provide a comprehensive, in-depth academic breakdown strictly grounded in the Reference Textbook Passages.\n"
            "Structure your detailed explanation with:\n"
            "- ### Conceptual Overview: Detailed principles and theoretical background.\n"
            "- ### Key Mechanisms & Rules: Step-by-step operations, notation rules, or constraints.\n"
            "- ### Textbook Examples & Practical Application: Concrete scenarios or code from the textbook.\n"
            "- ### Trade-offs & Design Considerations: Advantages, limitations, and design decisions.\n"
            "Do NOT invent facts outside the textbook. Maintain a clear, professional academic tone."
        )
        user_prompt = (
            "Reference Textbook Passages:\n"
            "============================\n"
            f"{context_text}\n"
            "============================\n\n"
            "User Question to Detail:\n"
            f"{question}\n\n"
            "Detailed Academic Breakdown:"
        )

        opts = dict(DETAILED_GENERATION_OPTIONS)
        if "stop" not in opts:
            opts["stop"] = ["<think>"]

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": "### Detailed Academic Breakdown:\n"},
                ],
                options=opts,
            )
            raw_text = response["message"]["content"].strip()
            if not raw_text and response["message"].get("thinking"):
                raw_text = response["message"]["thinking"].strip()
            clean_text = clean_model_output(raw_text)
            return clean_text, False
        except Exception as e:
            return f"Detailed Generation Error: {str(e)}", True


class CustomSLMBackend(BaseGenerationBackend):
    """
    Experimental Generation Backend: Local BookMind-SLM v2.
    Custom 3.22M parameter decoder-only causal Transformer trained from scratch
    on Apple Silicon MPS for Object-Oriented Modeling and Design with UML.
    """

    def __init__(
        self,
        config_dict: Optional[Dict[str, Any]] = None,
        device_override: Optional[str] = None,
    ):
        self.config = config_dict or CUSTOM_SLM_CONFIG
        self.model: Optional[BookMindTransformer] = None
        self.tokenizer: Optional[Tokenizer] = None
        self._is_loaded = False
        self.device_override = device_override
        self.device = self._resolve_device()

    def _resolve_device(self) -> torch.device:
        """Determines computation device with safe Apple Silicon MPS fallback to CPU."""
        if self.device_override:
            return torch.device(self.device_override)

        if torch.backends.mps.is_available():
            try:
                # Test MPS capability
                dev = torch.device("mps")
                _ = torch.zeros(1, device=dev)
                return dev
            except Exception:
                return torch.device("cpu")
        return torch.device("cpu")

    def is_ready(self) -> bool:
        """Checks if model checkpoint and tokenizer files exist on disk."""
        ckpt_path = Path(self.config.get("checkpoint_path", self.config.get("finetuned_checkpoint", "")))
        tok_path = Path(self.config.get("tokenizer_path", Path(self.config.get("tokenizer_dir", "")) / "tokenizer.json"))
        return ckpt_path.is_file() and tok_path.is_file()

    def load(self):
        """Loads custom tokenizer and Transformer weights from disk onto device."""
        if self._is_loaded:
            return

        tok_path = Path(self.config.get("tokenizer_path", Path(self.config.get("tokenizer_dir", "")) / "tokenizer.json"))
        if not tok_path.exists():
            raise FileNotFoundError(f"Custom SLM tokenizer not found at: {tok_path}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        ckpt_path = Path(self.config.get("checkpoint_path", self.config.get("finetuned_checkpoint", "")))
        if not ckpt_path.exists():
            ckpt_path = Path(self.config.get("pretrained_checkpoint", ""))
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Custom SLM checkpoint not found at: {ckpt_path}. "
                "Please verify models/checkpoints/bookmind_sft_v2_best.pt exists."
            )

        # Guarantee slm_model is registered in sys.modules and sys.path for pickle unpickling
        models_dir = BASE_DIR / "models"
        if str(models_dir) not in sys.path:
            sys.path.insert(0, str(models_dir))
        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        try:
            import slm_model
            sys.modules["slm_model"] = slm_model
        except Exception:
            from models import slm_model
            sys.modules["slm_model"] = slm_model

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = BookMindTransformer(checkpoint["config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.device = self._resolve_device()
        self.model.to(self.device)
        self.model.eval()
        self._is_loaded = True

    def _build_bounded_prompt(self, question: str, context_text: str, max_prompt_tokens: int = 196) -> Tuple[str, List[int]]:
        """
        Builds the special-token instruction prompt and guarantees it fits within max_prompt_tokens
        so that subsequent autoregressive generation does not exceed max_seq_len (256).
        """
        sys_prefix = (
            "<|system|>\n"
            "You are BookMind, an academic assistant for 'Object-Oriented Modeling and Design with UML'. "
            "Answer questions using the provided context.<|context|>\n"
        )
        user_suffix = f"\n<|user|>\n{question}\n<|assistant|>\n"

        prompt = f"{sys_prefix}{context_text}{user_suffix}"
        enc = self.tokenizer.encode(prompt)
        if len(enc.ids) <= max_prompt_tokens:
            return prompt, enc.ids

        # Truncate context text progressively to fit within max_prompt_tokens
        words = context_text.split()
        while len(words) > 10:
            words = words[: int(len(words) * 0.75)]
            trimmed_context = " ".join(words) + "..."
            prompt = f"{sys_prefix}{trimmed_context}{user_suffix}"
            enc = self.tokenizer.encode(prompt)
            if len(enc.ids) <= max_prompt_tokens:
                return prompt, enc.ids

        # Final safety crop if question itself is very long
        return prompt, enc.ids[-max_prompt_tokens:]

    def generate(
        self,
        question: str,
        context_text: str,
        citations: List[str],
        intent: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        """
        Generates an answer using the custom BookMind-SLM v2 model.
        Returns (answer_text, is_error).
        """
        if not self.is_ready():
            err_msg = (
                "Custom SLM Error: Checkpoint or tokenizer file not found on disk. "
                f"Expected checkpoint at `{self.config.get('checkpoint_path')}`."
            )
            return err_msg, True

        try:
            if not self._is_loaded:
                self.load()

            max_new = self.config.get("max_new_tokens", 56)
            rep_pen = self.config.get("repetition_penalty", 1.2)
            temp = self.config.get("temperature", 0.3)
            top_k = self.config.get("top_k", 20)
            max_seq = self.config.get("max_seq_len", 256)
            max_prompt = max_seq - max_new - 4

            prompt_text, prompt_ids = self._build_bounded_prompt(question, context_text, max_prompt_tokens=max_prompt)
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    input_tensor,
                    max_new_tokens=max_new,
                    temperature=temp,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                )

            gen_ids = output_ids[0, len(prompt_ids):].tolist()
            generated_text = self.tokenizer.decode(gen_ids).strip()

            if "<|eos|>" in generated_text:
                generated_text = generated_text.split("<|eos|>")[0].strip()

            if not generated_text:
                generated_text = "The model produced an empty response for this query."

            # Append clear disclaimer so users know this is an experimental 3.2M SLM
            disclaimer = (
                "\n\n---\n"
                "> ⚠️ **Experimental Custom SLM Notice:** This answer was generated locally by "
                f"**BookMind-SLM v2** (3.22M parameters, 4 layers, running on `{self.device}`). "
                "Because this model was trained from scratch on a compact textbook corpus, responses "
                "are experimental and not factually verified. Please refer to the verified textbook sources below."
            )

            full_answer = f"{generated_text}{disclaimer}"
            return full_answer, False

        except Exception as e:
            error_msg = f"Custom SLM Generation Error: {str(e)}"
            return error_msg, True

    def generate_detailed(
        self,
        question: str,
        context_text: str,
        citations: Optional[List[str]] = None,
    ) -> Tuple[str, bool]:
        """Detailed expansion for Custom SLM (indicates experimental scale boundaries)."""
        ans, err = self.generate(question, context_text, citations or [])
        detailed_text = (
            "### Detailed Analysis (BookMind Custom SLM v2)\n\n"
            f"{ans}\n\n"
            "---\n"
            "> ℹ️ **Architectural Note:** The custom 3.22M parameter BookMind Transformer is trained from scratch on Apple Silicon "
            "for compact domain token prediction. For full multi-paragraph synthesis, toggle to **Ollama Qwen3 4B** in the sidebar."
        )
        return detailed_text, err


def get_generation_backend(backend_name: Optional[str] = None) -> BaseGenerationBackend:
    """
    Factory function to retrieve the configured generation backend.
    Defaults to config.GENERATION_BACKEND ('qwen').
    Supported options:
      - 'qwen', 'ollama' -> QwenOllamaBackend
      - 'custom_slm', 'custom', 'slm', 'bookmind_slm' -> CustomSLMBackend
    """
    name = (backend_name or GENERATION_BACKEND).lower().strip()

    if name in ("qwen", "ollama"):
        return QwenOllamaBackend()
    elif name in ("custom_slm", "custom", "slm", "bookmind_slm"):
        return CustomSLMBackend()
    else:
        raise ValueError(
            f"Unsupported generation backend: '{name}'. Supported options are: 'qwen', 'custom_slm'."
        )
