const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1280,height:940}});
 const errors=[];
 page.on("pageerror",e=>errors.push(e.message));
 page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
 page.setDefaultTimeout(4000);
 await page.goto(pathToFileURL(path.resolve("index.html")).href);
 assert.deepEqual(errors,[]);
 assert(await page.isVisible("#details"));
 if(process.env.WIT_SCREEN)await page.screenshot({path:process.env.WIT_SCREEN});
 const pixels=()=>page.evaluate(()=>document.querySelector("#right").toDataURL());
 const original=await pixels();
 await page.click("#heat");assert.notEqual(await pixels(),original);
 await page.selectOption("#sample","outside");
 assert(await page.isHidden("#details"));
 assert(await page.isDisabled("#verdict"));
 const [download]=await Promise.all([page.waitForEvent("download"),page.click("#save")]);
 const record=JSON.parse(require("node:fs").readFileSync(await download.path(),"utf8"));
 assert.equal(record.state,"outside");
 await page.selectOption("#sample","same");
 await page.selectOption("#verdict",{index:1});
 await page.click("#swap");
 assert.equal(await page.inputValue("#verdict"),"");
 assert(await page.isHidden("#details"));
 const img=await page.evaluate(()=>panels[0].photo.canvas.toDataURL("image/jpeg").split(",")[1]);
 for(const i of [0,1]){
   await page.locator("input[type=file]").nth(i).setInputFiles({name:"local.jpg",mimeType:"image/jpeg",buffer:Buffer.from(img,"base64")});
   await page.waitForFunction(n=>document.querySelector("#sample").value==="real"&&!!panels[n].photo,i);
 }
 await page.check("#confirm");
 for(const i of [0,1]){
   const c=page.locator("article canvas").nth(i);
   for(const [x,y] of [[50,50],[480,50],[480,270],[50,270]])await c.click({position:{x,y}});
 }
 await page.locator("article canvas").nth(1).click({position:{x:300,y:160}});
 assert(await page.isVisible("#details"));
 await page.click("#undo");assert(await page.isHidden("#details"));
 await page.setViewportSize({width:390,height:820});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=390));
 assert.deepEqual(errors,[]);
 console.log("Chrome OK: local JPEG, projection, heat, outside, export, reset, undo, mobile width");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
