# Third-Party Notices

AuthMem-Bench builds normalized base histories and paired counterfactuals from the two upstream datasets listed below.

## tau2-bench

- **Source**: https://github.com/sierra-research/tau2-bench
- **Revision**: `5ebebbe827b455b3ed04fcb9294235c6ef4e5fd6`
- **License**: MIT
- **Copyright**: Copyright (c) 2025 Sierra Research

Selected reward-one rollouts were normalized to a canonical tool-calling schema, split by entity-connected components, and augmented with synthetic counterfactual episodes.

> MIT License
>
> Copyright (c) 2025 Sierra Research
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## APIGen-MT-5k

- **Source**: https://huggingface.co/datasets/Salesforce/APIGen-MT-5k
- **Revision**: `abc4a517d67c541f85f6470cbd8fd3186b36830e` (`apigen-mt_5k.json`)
- **License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0), https://creativecommons.org/licenses/by-nc/4.0/

Selected trajectories were normalized to the same canonical tool-calling schema, split by entity-connected components, and augmented with synthetic counterfactual episodes. Per the upstream dataset notice, part of APIGen-MT-5k was generated using GPT-4 and should not be used to develop models that compete with OpenAI; that notice continues to apply to derived records.
