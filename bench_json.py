import os
import time
from random import randint, seed
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams


def build_schemas():
    """
    A small pool of relatively complex, nested JSON Schemas chosen to
    stress guided decoding while avoiding features that are often
    unsupported or slow across backends (e.g., regex pattern, numeric ranges).
    """
    schemas = []

    # 1) Resume-like schema
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Resume",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string"},
            "email": {"type": "string"},
            "location": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "city": {"type": "string"},
                    "country": {"type": "string"}
                },
                "required": ["city", "country"]
            },
            "skills": {"type": "array", "items": {"type": "string"}},
            "experience": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "company": {"type": "string"},
                        "title": {"type": "string"},
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                        "achievements": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "technologies": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": ["company", "title", "start"]
                }
            },
            "education": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "institution": {"type": "string"},
                        "degree": {"type": "string"},
                        "year": {"type": "string"}
                    },
                    "required": ["institution", "degree"]
                }
            }
        },
        "required": ["name", "skills", "experience"]
    })

    # 2) Ecommerce order schema
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Order",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "order_id": {"type": "string"},
            "currency": {"type": "string", "enum": ["USD", "EUR", "JPY", "GBP", "CNY"]},
            "customer": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"},
                    "addresses": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "type": {"type": "string", "enum": ["shipping", "billing"]},
                                "line1": {"type": "string"},
                                "city": {"type": "string"},
                                "country": {"type": "string"}
                            },
                            "required": ["type", "line1", "city", "country"]
                        }
                    }
                },
                "required": ["name"]
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "sku": {"type": "string"},
                        "name": {"type": "string"},
                        "quantity": {"type": "integer"},
                        "price": {"type": "number"}
                    },
                    "required": ["sku", "quantity", "price"]
                }
            },
            "totals": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "subtotal": {"type": "number"},
                    "tax": {"type": "number"},
                    "shipping": {"type": "number"},
                    "grand_total": {"type": "number"}
                },
                "required": ["subtotal", "grand_total"]
            },
            "notes": {"type": "string"}
        },
        "required": ["order_id", "items", "currency", "totals"]
    })

    # 3) Event log schema
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "EventLog",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "application": {"type": "string"},
            "environment": {"type": "string", "enum": ["prod", "staging", "dev"]},
            "events": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "timestamp": {"type": "string"},
                        "level": {"type": "string", "enum": ["DEBUG", "INFO", "WARN", "ERROR"]},
                        "message": {"type": "string"},
                        "context": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "user_id": {"type": "string"},
                                "session_id": {"type": "string"},
                                "tags": {"type": "array", "items": {"type": "string"}},
                                "metadata": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"}
                                }
                            }
                        }
                    },
                    "required": ["timestamp", "level", "message"]
                }
            }
        },
        "required": ["application", "events"]
    })

    # 4) Research paper metadata
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Paper",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "abstract": {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}},
            "authors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "affiliation": {"type": "string"},
                        "orcid": {"type": "string"}
                    },
                    "required": ["name"]
                }
            },
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "heading": {"type": "string"},
                        "paragraphs": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["heading", "paragraphs"]
                }
            },
            "references": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["title", "authors"]
    })

    # 5) Travel itinerary
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Itinerary",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "trip_id": {"type": "string"},
            "traveler": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"}
                },
                "required": ["name"]
            },
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "type": {"type": "string", "enum": ["flight", "hotel", "activity", "train"]},
                        "start_time": {"type": "string"},
                        "end_time": {"type": "string"},
                        "location": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name": {"type": "string"},
                                "city": {"type": "string"},
                                "country": {"type": "string"}
                            }
                        },
                        "details": {"type": "object"}  # free-form bag for stress
                    },
                    "required": ["type"]
                }
            }
        },
        "required": ["trip_id", "segments"]
    })

    # 6) Project plan
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ProjectPlan",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "project": {"type": "string"},
            "milestones": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "due_date": {"type": "string"},
                        "owners": {"type": "array", "items": {"type": "string"}},
                        "tasks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "title": {"type": "string"},
                                    "status": {"type": "string", "enum": ["todo", "in_progress", "done"]},
                                    "assignees": {"type": "array", "items": {"type": "string"}},
                                    "notes": {"type": "string"}
                                },
                                "required": ["title", "status"]
                            }
                        }
                    },
                    "required": ["name"]
                }
            }
        },
        "required": ["project", "milestones"]
    })

    # 7) QA report
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "QAReport",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "suite": {"type": "string"},
            "tests": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "status": {"type": "string", "enum": ["pass", "fail", "skip"]},
                        "logs": {"type": "array", "items": {"type": "string"}},
                        "metrics": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "precision": {"type": "number"},
                                "recall": {"type": "number"},
                                "f1": {"type": "number"}
                            }
                        }
                    },
                    "required": ["name", "status"]
                }
            }
        },
        "required": ["suite", "tests"]
    })

    # 8) Knowledge graph slice
    schemas.append({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Graph",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "label": {"type": "string", "enum": ["Person", "Company", "Paper", "Place"]},
                        "properties": {"type": "object", "additionalProperties": {"type": "string"}}
                    },
                    "required": ["id", "label"]
                }
            },
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "source": {"type": "string"},
                        "target": {"type": "string"},
                        "type": {"type": "string", "enum": ["KNOWS", "WORKS_AT", "AUTHORED", "LOCATED_IN"]}
                    },
                    "required": ["source", "target", "type"]
                }
            }
        },
        "required": ["nodes", "edges"]
    })

    return schemas


def main():
    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-4B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    # Random prompt token-ids (unchanged benchmark style)
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))]
                        for _ in range(num_seqs)]

    # vLLM expects dicts when providing token IDs directly
    prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    # Build a pool of JSON Schemas and cycle through them across requests
    schemas = build_schemas()

    # Per-request SamplingParams with JSON guided decoding
    sampling_params = []
    for i in range(num_seqs):
        schema = schemas[i % len(schemas)]
        guided = GuidedDecodingParams(json=schema)  # JSON Schema–guided generation
        sp = SamplingParams(
            temperature=0.6,
            ignore_eos=True,
            max_tokens=randint(100, max_ouput_len),
            guided_decoding=guided,
        )
        sampling_params.append(sp)

    # Warm-up (unchanged)
    llm.generate(["Benchmark: "], SamplingParams())

    # Timed run
    t0 = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    dt = time.time() - t0

    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / dt
    print(f"Total: {total_tokens}tok, Time: {dt:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
