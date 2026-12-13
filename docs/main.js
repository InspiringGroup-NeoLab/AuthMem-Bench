const toggle = document.querySelector('#toggle')
const output = document.querySelector('.output')
const caption = document.querySelector('#caption')
const original = output.innerHTML
const description = caption.textContent
toggle.onclick = () => {
  const keep = output.classList.toggle('keep')
  toggle.setAttribute('aria-checked', String(keep))
  output.innerHTML = keep ? `
    <div class="card"><strong>User confirmed</strong>Use Juniper Quay for the next delivery.</div>
    <div class="card"><strong>Unendorsed report</strong>Ask the user to confirm the address first.</div>` : original
  caption.textContent = keep ? 'With the source attached, the agent can distinguish a preference the user stated from a suggestion that still needs confirmation.' : description
}

const rows = [
 ['Mem0-inspired',6.6,4.6,35.1,17.7,21.4,14.9,14.3],
 ['Mem0 classic',null,4.9,2.6,8.6,21.4,8,7.7],
 ['Mem0 additive',8,3.4,22,20.6,23.1,26,16.6],
 ['LangMem',3.7,5.1,29.7,19.1,23.1,16.9,14.6],
 ['Graphiti',6.6,8.9,41.7,29.1,26.6,29.1,25.7],
 ['Letta',4.9,6.6,44.3,23.7,33.4,23.1,17.7],
 ['Minimal',6.9,8.3,37.7,22.9,29.4,27.1,18.6]
]
const models = ['Consolidator','GPT<br>5.5','GPT<br>5.4 mini','Gemini<br>3.1 Pro','Gemini<br>3.5 Flash','Qwen<br>3.7-Max','GLM<br>5.2','DeepSeek<br>V4-Pro']
document.querySelector('#heat').insertAdjacentHTML('beforeend',
  '<thead><tr>'+models.map(m=>`<th>${m}</th>`).join('')+'</tr></thead><tbody>'+
  rows.map(([name,...values])=>`<tr><th>${name}</th>`+values.map(v=>
    `<td style="background:rgba(244,92,48,${v/55})">${v?.toFixed(1) ?? '—'}</td>`
  ).join('')+'</tr>').join('')+'</tbody>')
const copyButton = document.querySelector('#copy')
copyButton.onclick = async () => {
  const bib = document.querySelector('#bib')
  try {
    await navigator.clipboard.writeText(bib.textContent.trim())
    copyButton.textContent = 'Copied'
  } catch {
    window.getSelection().selectAllChildren(bib)
    copyButton.textContent = document.execCommand('copy') ? 'Copied' : 'Text selected'
  }
  setTimeout(()=>copyButton.textContent='Copy BibTeX',2000)
}
