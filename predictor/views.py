from django.shortcuts import render
import joblib

model = joblib.load("knn_model.pkl")


def home(request):
    result = None

    if request.method == "POST":

        income = float(request.POST['income'])
        credit = float(request.POST['credit'])
        loan = float(request.POST['loan'])
        exp = float(request.POST['exp'])

        prediction = model.predict([[income, credit, loan, exp]])

        if prediction[0] == 1:
            result = "Loan Approved"
        else:
            result = "Loan Rejected"

    return render(request, "index.html", {"result": result})


from django.shortcuts import render

# Create your views here.
