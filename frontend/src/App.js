import React,{useState} from "react"
import axios from "axios"
import "./App.css"

function App(){

const [file,setFile]=useState(null)
const [preview,setPreview]=useState(null)
const [annotated,setAnnotated]=useState(null)
const [prediction,setPrediction]=useState("")
const [confidence,setConfidence]=useState("")
const [explanation,setExplanation]=useState("")
const [loading,setLoading]=useState(false)

const handleFileChange=(e)=>{

const selected=e.target.files[0]

if(!selected) return

setFile(selected)
setPreview(URL.createObjectURL(selected))

setAnnotated(null)
setPrediction("")
setConfidence("")
setExplanation("")

}

const handlePredict=async()=>{

if(!file){
alert("Upload an X-ray image first")
return
}

const formData=new FormData()
formData.append("file",file)

try{

setLoading(true)

const res=await axios.post(
"http://127.0.0.1:8000/predict",
formData
)

setPrediction(res.data.prediction)

const percent=(res.data.confidence*100).toFixed(2)
setConfidence(percent)

setExplanation(res.data.explanation)

setAnnotated(`data:image/jpeg;base64,${res.data.annotated_image}`)

}catch(err){

console.error(err)
alert("Processing failed")

}

setLoading(false)

}

return(

<div className="page">

<div className="card">

<h1>Lung Disease Detection</h1>

<p className="subtitle">
Upload a chest X-ray image for analysis
</p>

<input type="file" onChange={handleFileChange} />

{preview && (

<div className="image-panel">

<div className="image-card">

<h3>Original Scan</h3>

<img
src={preview}
alt="Original"
className="scan-image"
/>

</div>

{annotated && (

<div className="image-card">

<h3>Detected Regions</h3>

<img
src={annotated}
alt="Annotated"
className="scan-image"
/>

</div>

)}

</div>

)}

<button
className="predict-btn"
onClick={handlePredict}
>

{loading ? "Processing..." : "Analyze Image"}

</button>

{prediction && (

<div className="result">

<h2>{prediction}</h2>

<div className="confidence-bar">
<div
className="confidence-fill"
style={{width:`${confidence}%`}}
></div>
</div>

<p className="confidence-text">
{confidence}% confidence
</p>

<p className="explanation">
{explanation}
</p>

</div>

)}

</div>

</div>

)

}

export default App