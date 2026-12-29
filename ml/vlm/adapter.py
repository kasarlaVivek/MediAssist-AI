"""Lazy, GPU-only MedGemma inference; no substitute predictions."""
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_config(path=ROOT / "config/medgemma.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class MedGemma:
    def __init__(self, config=None):
        self.config = dict(config or read_config())
        self.model = None
        self.metadata = None

    def load(self):
        if self.model is not None:
            return self
        import torch
        import transformers
        from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
        from huggingface_hub import HfApi

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for this Phase 4 adapter. Use the GPU Colab notebook.")
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("Set HF_TOKEN after accepting the MedGemma gated access terms.")
        cfg = self.config
        if cfg["model_id"] != "google/medgemma-1.5-4b-it":
            raise ValueError("Unexpected model ID.")
        precision = cfg["quantization"]
        if precision not in {"nf4", "fp16", "bf16"}:
            raise ValueError("Choose nf4, fp16 or bf16.")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU lacks BF16 support; choose nf4 or fp16.")
        self.dtype = torch.bfloat16 if precision == "bf16" or (
            precision == "nf4" and torch.cuda.is_bf16_supported()) else torch.float16
        revision = HfApi().model_info(cfg["model_id"], revision=cfg["revision"], token=token).sha
        if not revision:
            raise RuntimeError("Could not resolve model commit.")
        kwargs = dict(token=token, revision=revision, torch_dtype=self.dtype, device_map={"": 0})
        if precision == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype)
        self.processor = AutoProcessor.from_pretrained(cfg["model_id"], token=token, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(cfg["model_id"], **kwargs).eval()
        self.metadata = {
            "model_id": cfg["model_id"], "revision": revision,
            "quantization": precision, "compute_dtype": str(self.dtype),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "max_new_tokens": int(cfg["max_new_tokens"]), "do_sample": False,
        }
        return self

    def generate_text(self, prompt, *, max_new_tokens=None):
        """Text-only generation with the same pinned GPU model; no dummy image."""
        return self.generate(None, prompt, max_new_tokens=max_new_tokens)

    def generate(self, image, prompt, *, max_new_tokens=None):
        import torch
        self.load()
        cap = int(self.config["max_new_tokens"] if max_new_tokens is None else max_new_tokens)
        if not 1 <= cap <= int(self.config["max_new_tokens"]):
            raise ValueError("Generation token cap outside configured limits.")
        content = [] if image is None else [{"type": "image", "image": image}]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        if image is None:
            # Render the same chat template but tokenize text only. No pixel values.
            rendered = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = self.processor.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        else:
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
        inputs = {k: v.to(device="cuda:0", dtype=self.dtype) if v.is_floating_point()
                  else v.to("cuda:0") for k, v in inputs.items()}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=cap,
                                            do_sample=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        continuation = generated[0, inputs["input_ids"].shape[-1]:]
        n_tokens = int(continuation.numel())
        eos = self.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        ended = n_tokens > 0 and int(continuation[-1].item()) in eos_ids
        output = self.processor.decode(continuation, skip_special_tokens=True).strip()
        return output, {**self.metadata, "max_new_tokens": cap, "generated_tokens": n_tokens,
                        "token_limit_reached": n_tokens >= cap and not ended,
                        "generation_seconds": round(elapsed, 3),
                        "peak_allocated_mib": round(torch.cuda.max_memory_allocated()/2**20, 1)}

    def generate_text_refined(self, prompt, *, max_new_tokens, allowed_responses=None):
        """Phase 5.1 text only; explicit terminal line plus optional finite-choice decoding.
        Image-mode generate() is intentionally unchanged.
        """
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from .text_constraints import completed, PrefixChoices
        self.load()
        cap=int(max_new_tokens)
        if not 1 <= cap <= min(256,int(self.config["max_new_tokens"])):
            raise ValueError("Invalid text generation cap.")
        tokenizer=self.processor.tokenizer
        messages=[{"role":"user","content":[{"type":"text","text":prompt}]}]
        rendered=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
        inputs=tokenizer(rendered,add_special_tokens=False,return_tensors="pt")
        inputs={k:v.to("cuda:0") for k,v in inputs.items()}
        start_len=inputs["input_ids"].shape[-1]
        eos=self.model.generation_config.eos_token_id
        eos_ids=set([eos] if isinstance(eos,int) else (eos or []))
        if tokenizer.eos_token_id is not None:
            eos_ids.add(tokenizer.eos_token_id)
        vocab=tokenizer.get_vocab()
        if "<end_of_turn>" in vocab:
            eos_ids.add(vocab["<end_of_turn>"])
        if not eos_ids:
            raise ValueError("No recognized end token.")
        class EndLine(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                # Inspect only newly generated text, never the input prompt.
                return torch.tensor([completed(tokenizer.decode(row[start_len:],skip_special_tokens=True))
                                     for row in input_ids],device=input_ids.device,dtype=torch.bool)
        options={"max_new_tokens":cap,"do_sample":False,"num_beams":1,
                 "eos_token_id":sorted(eos_ids),"stopping_criteria":StoppingCriteriaList([EndLine()]),
                 "repetition_penalty":1.05 if allowed_responses is None else 1.0}
        if allowed_responses is not None:
            # Tokenizer round-trip must preserve every choice and fit the budget.
            sequences=[]
            for response in allowed_responses:
                seq=tokenizer.encode(response,add_special_tokens=False)
                if tokenizer.decode(seq,skip_special_tokens=True).strip()!=response or len(seq)>cap:
                    raise ValueError("Response grammar cannot be represented by tokenizer.")
                sequences.append(seq)
            trie=PrefixChoices(sequences,eos_ids)
            options["prefix_allowed_tokens_fn"]=lambda batch_id,ids:trie.allowed(ids[start_len:].tolist())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.inference_mode():
            generated=self.model.generate(**inputs,**options)
        torch.cuda.synchronize()
        continuation=generated[0,start_len:]
        n=int(continuation.numel())
        raw=tokenizer.decode(continuation,skip_special_tokens=True).strip()
        reason=("end_marker" if completed(raw) else
                "eos" if n and int(continuation[-1].item()) in eos_ids else
                "token_limit" if n>=cap else "other")
        return raw,{**self.metadata,"max_new_tokens":cap,"generated_tokens":n,
                    "token_limit_reached":reason=="token_limit","termination_reason":reason,
                    "generation_seconds":round(time.perf_counter()-start,3),
                    "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,1)}

    def generate_image_choice(self, image, prompt, *, max_new_tokens=16):
        """Phase 8.2.1: real image-conditioned decoding, strict A/B/U grammar."""
        import torch
        from .text_constraints import PrefixChoices, finite_choice_sequences, finished_choice
        if image is None:
            raise ValueError("Image required for MRI choice generation.")
        self.load()
        cap=int(max_new_tokens)
        if not 2<=cap<=min(32,int(self.config["max_new_tokens"])):
            raise ValueError("Unsupported choice token cap.")
        tokenizer=self.processor.tokenizer
        messages=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":prompt}]}]
        inputs=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                                                  return_dict=True,return_tensors="pt")
        if "pixel_values" not in inputs:
            raise ValueError("Image processor did not produce pixel values.")
        inputs={k:v.to(device="cuda:0",dtype=self.dtype) if v.is_floating_point() else v.to("cuda:0")
                for k,v in inputs.items()}
        start_len=inputs["input_ids"].shape[-1]
        eos=self.model.generation_config.eos_token_id
        eos_ids=set([eos] if isinstance(eos,int) else (eos or []))
        if tokenizer.eos_token_id is not None:
            eos_ids.add(tokenizer.eos_token_id)
        vocab=tokenizer.get_vocab()
        if "<end_of_turn>" in vocab:
            eos_ids.add(vocab["<end_of_turn>"])
        if not eos_ids:
            raise ValueError("Missing recognized end token.")
        sequences=finite_choice_sequences(tokenizer,("A","B","U"),cap,eos_ids)
        trie=PrefixChoices(list(sequences),eos_ids)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=cap,do_sample=False,num_beams=1,
                    eos_token_id=sorted(eos_ids),forced_bos_token_id=None,forced_eos_token_id=None,
                    renormalize_logits=True,prefix_allowed_tokens_fn=lambda _,ids:trie.allowed(ids[start_len:].tolist()))
        torch.cuda.synchronize()
        continuation=generated[0,start_len:].tolist()
        choice=finished_choice(continuation,sequences,eos_ids)
        n=len(continuation)
        reason="choice_eos" if choice else ("token_limit" if n>=cap else "invalid_termination")
        return choice,{**self.metadata,"max_new_tokens":cap,"generated_tokens":n,"token_limit_reached":reason=="token_limit",
                       "termination_reason":reason,"grammar":"A/B/U+EOS","constrained":True,
                       "generation_seconds":round(time.perf_counter()-start,3),
                       "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,1)}
