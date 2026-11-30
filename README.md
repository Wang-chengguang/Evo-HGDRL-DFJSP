# Evo-HGDRL-DFJSP

**Dynamic Flexible Job Shop Scheduling via Offline Dual-Loop LLM-Evolved Heterogeneous Graph Reinforcement Learning**

Evo-HGDRL solves the Dynamic Flexible Job Shop Scheduling Problem with Compound Disturbances (**DFJSP-CD**)—concurrent Poisson order insertions, stochastic machine breakdowns with operation requeuing, and machine-specific sequence-dependent setup times (SDST)—under strict non-anticipatory information constraints and unified deterministic hard-constraint verification (`HCER = 0.00%`).

## Key Architecture

1. **Event-Driven DFJSP-CD Simulator & Hard-Constraint Verifier (`env/`)**
   - Non-anticipatory discrete-event simulator enforcing zero future information leakage.
   - Unified deterministic hard-constraint verifier auditing all 6 constraint classes (`HCER`).
   - Scale-invariant dynamic heterogeneous disjunctive graph builder (`HeteroGraphData`) and Brandimarte `Mk01–Mk10` dynamic benchmark loader.

2. **Offline Sequential Dual-Loop LLM Evolution (`llm_evo/`)**
   - **Inner Loop A (`Rule-Evo`)**: Quality-gated, behaviorally complementary dispatching rule portfolio synthesis with AST static safety verification and sandbox evaluation.
   - **Inner Loop B (`Reward-Evo`)**: Trajectory-reflection reward evolution with empirical sanity checks (terminal monotonicity, step-boundedness, closed-loop non-oscillation) under the frozen rule portfolio.
   - Includes a deterministic zero-cost `MockLLMClient` for offline testing without external API calls.

3. **Online Zero-LLM Residual-HGAT-PPO (`drl/`)**
   - Pure PyTorch edge-conditioned bidirectional GATv2 encoder with adaptive gated residual fusion (`Residual-HGAT-PPO`), plus baselines (`MLP-PPO`, `DirectHGNN-PPO`, `Double-DQN`, `RH-GA`).
   - Online scheduling runs strictly without LLM API calls or reward evaluation.

## Repository Structure

```text
Evo-HGDRL-DFJSP/
├── .env.example                     # Template for optional OpenAI-compatible LLM credentials
├── .gitignore
├── LICENSE
├── requirements.txt
├── configs/
│   └── default.yaml                 # Default environment, DRL, and offline evolution settings
├── data/
│   └── brandimarte/Mk01..Mk10.fjs   # Public Brandimarte FJSP benchmark instances
├── env/
│   ├── instance_gen.py              # Synthetic DFJSP-CD generator & .fjs dynamic converter
│   ├── public_fjs_bench.py          # Brandimarte Mk01-Mk10 dynamic benchmark loader
│   ├── des_simulator.py             # Non-anticipatory DES simulator & hard-constraint verifier
│   ├── baseline_rules.py            # Classic dispatching and breakdown-recovery rules
│   └── graph_builder.py             # Scale-invariant heterogeneous disjunctive graph builder
├── drl/
│   ├── hgat_encoder.py              # Edge-conditioned Residual-HGAT & MLP encoders
│   ├── scheduling_env.py            # Event-driven RL environment with legal action masking
│   ├── ppo_agent.py                 # Action-masked PPO with per-episode GAE normalization
│   ├── reward_baseline.py           # Handcrafted dense/sparse baseline rewards
│   ├── direct_hgnn_ppo.py           # End-to-end direct operation-machine pair HGNN-PPO baseline
│   ├── dqn_baseline.py              # Double-DQN baseline
│   └── rh_ga_baseline.py            # Rolling-Horizon Genetic Algorithm baseline
├── llm_evo/
│   ├── llm_client.py                # Generic OpenAI-compatible HTTP client & MockLLMClient
│   ├── sandbox_verifier.py          # AST static safety checker & HCER=0% verification sandbox
│   ├── rule_evolver.py              # Inner Loop A: quality-gated complementary Rule-Evo
│   └── reward_evolver.py            # Inner Loop B: trajectory-reflection Reward-Evo
├── experiments/
│   ├── train_hgat_ppo.py            # Train & evaluate Residual-HGAT-PPO vs MLP-PPO
│   ├── run_evolution.py             # Offline sequential dual-loop evolution + policy training
│   ├── run_benchmark.py             # Multi-seed cross-scale benchmark runner
│   ├── run_2x2_ablation_k6.py       # Controlled K=6 2x2 rule/reward ablation runner
│   ├── run_milp_and_case_study.py   # Small-scale HiGHS MILP comparison & 8-CNC cell simulation
│   └── setup_and_smoke_v2.py        # Benchmark fetch & baseline smoke test
└── tests/
    ├── test_step1_env.py            # Simulator, causality & hard-constraint verifier unit tests
    ├── test_step2_drl.py            # HGAT encoder, gradient flow & PPO unit tests
    └── test_step3_llm_evo.py        # AST sandbox & MockLLM offline dual-loop unit tests
```

## Installation

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Quick Start

### 1. Run Unit Tests (No API Key Required)

```bash
pytest tests/ -v
```

### 2. Zero-Cost Offline Evolution Dry Run (`MockLLMClient`)

```bash
python -u experiments/run_evolution.py --mock --rule-gens 1 --reward-gens 1 --proxy-episodes 8 --train-episodes 12
```

### 3. Live Offline Dual-Loop Evolution (Optional OpenAI-Compatible API)

Copy `.env.example` to `.env` and fill in your own endpoint and API key:

```bash
cp .env.example .env
# Edit .env with LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL_ID
python -u experiments/run_evolution.py --out-dir outputs/evolution
```

### 4. Multi-Seed Cross-Scale Benchmark

```bash
python -u experiments/run_benchmark.py --mode fast --rules-file outputs/evolution/evolved_rules.py --reward-file outputs/evolution/evolved_reward.py
```

## Notes on Reproducibility & Safety

- All generated rules and reward functions pass AST static safety screening (disallowing file I/O, network, and OS calls) and deterministic simulation verification (`HCER = 0.00%`).
- Online inference runs locally on CPU/GPU using only PyTorch and the exported rule module, requiring **zero** online LLM API calls.
