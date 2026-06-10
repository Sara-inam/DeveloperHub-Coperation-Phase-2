document.getElementById("form").addEventListener("submit", async function(e) {
    e.preventDefault();

    const formData = new FormData(e.target);
    let data = {};

    formData.forEach((value, key) => {
        data[key] = value;
    });

    const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    });

    const result = await res.json();

    document.getElementById("result").innerText =
        "Prediction: " + result.churn_prediction;
});