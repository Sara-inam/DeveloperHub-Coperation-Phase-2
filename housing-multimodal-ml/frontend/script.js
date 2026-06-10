document.getElementById("form").addEventListener("submit", async function(e){
    e.preventDefault();

    let formData = new FormData();
    formData.append("image", document.getElementById("image").files[0]);
    formData.append("bedrooms", document.getElementById("bedrooms").value);
    formData.append("bathrooms", document.getElementById("bathrooms").value);
    formData.append("sqft", document.getElementById("sqft").value);
    formData.append("location_score", document.getElementById("location").value);

    let res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData
    });

    let data = await res.json();
    document.getElementById("result").innerText =
        "Predicted Price: $" + data.predicted_price.toFixed(2);
});