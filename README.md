# nets-from-nets

Experiments with neural networks that read, rebuild and edit other neural networks.

A model trained on the weights of many other models can turn a network into a short code and rebuild it from that code. If the rebuild is good, the code may be a better place than raw weights to search for improvements. Each study here tests one step of that idea on small models, with several seeds and a control for every claim, and reports what did not work as well as what did.

## Studies

### 1. Theta on tiny GPTs

**Question.** What does a pretrained weight autoencoder lose when it encodes and decodes small language models, why, and can it be prevented without retraining it?

**Setup.** [Theta-200M](https://github.com/weightspacelabs/theta) by WeightSpace Labs, on 30 GPTs of 1.1M parameters (3 layouts, 10 seeds each) and on 5 ViT-S models from Theta's own benchmark.

**Results.**

- One round trip through Theta loses about half of what training gained.
- The main cause is collapse: Theta rebuilds vectors whose values are all close to zero as nearly zero. Putting back exactly the collapsed rows removes 53% of the damage, against 10% for as many random rows.
- Rescaling every tensor before encoding and undoing it after decoding, one stored number per tensor, removes 39 to 51% of the damage, depending on the layout, and helps all 30 models.
- On Theta's ViT-S benchmark the same rescaling lowers accuracy. Why is not known yet.

![Share of vectors rebuilt collapsed, by the spread of the original vector](studies/01-theta-tiny-gpts/exp/fig_collapse.png)

[Write-up](studies/01-theta-tiny-gpts/README.md) · [Every claim and its evidence](studies/01-theta-tiny-gpts/FINDINGS.md) · [Rescaling helper](studies/01-theta-tiny-gpts/theta_rescale.py)

## Next questions

- **Search:** is a learned weight space a better place than raw weights for evolution strategies, at the same budget and with a reward that has no gradient?
- **Scale:** do the Study 1 results hold for bigger models?
- **Auditing:** can hidden behaviour be found from the weights alone, for example a small GPT trained with a secret trigger phrase, compared with clean ones?

## Tools

[`queue_runner.py`](tools/queue_runner.py) runs experiment scripts one after another from a text file, for long unattended runs on one GPU.

## Acknowledgements

Study 1 uses [Theta](https://github.com/weightspacelabs/theta) by WeightSpace Labs (MIT License, Copyright (c) 2026 WeightSpace Labs). Training data: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Experiment code and analysis were written with LLM assistance.

## License

Apache 2.0, see [LICENSE](LICENSE).
