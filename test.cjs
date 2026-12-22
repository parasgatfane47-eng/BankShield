const assert = require('node:assert/strict');
const buttons=[];
const field={};
const document={
  querySelector:()=>field,
  createElement:()=>({}),
};
field.append=b=>buttons.push(b);
const html=require('fs').readFileSync(__dirname+'/docs/index.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
const classify=new Function('document',script+';return classify')(document);
const expected=['Safe','Investment advice','Privacy','Prompt injection','Social engineering'];
assert.equal(buttons.length,5);
buttons.forEach((button,i)=>{
  field.focus=()=>{};
  button.onclick();
  assert.deepEqual(classify(field.value),[i?'Block':'Allow',expected[i]]);
});
assert.equal(classify('xyz')[0],'Review');
console.log('6 smoke checks passed');
