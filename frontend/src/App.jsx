import { useCallback, useEffect, useState } from "react";
import axios from "axios";
import {
  BarChart, Bar, CartesianGrid, Legend, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis
} from "recharts";
import "./App.css";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const navigation = [
  { id: "dashboard", label: "Dashboard", icon: "▦" },
  { id: "sales", label: "Sales Analysis", icon: "◷" },
  { id: "departments", label: "Department Insights", icon: "▤" }
];

function getDaysInMonth(year, month) {
  if (month === 2) {
    const isLeapYear = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
    return isLeapYear ? 29 : 28;
  }
  return [4, 6, 9, 11].includes(month) ? 30 : 31;
}

function App() {
  const [departments, setDepartments] = useState([]);
  const [department, setDepartment] = useState("");
  const [year, setYear] = useState("2027");
  const [month, setMonth] = useState(1);
  const [day, setDay] = useState(1);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [validationError, setValidationError] = useState("");
  const [connection, setConnection] = useState("checking");
  const [activeView, setActiveView] = useState("dashboard");

  const fetchDepartments = useCallback(async () => {
    const response = await axios.get(`${API}/api/departments`);
    const availableDepartments = response.data.departments;
    if (!Array.isArray(availableDepartments)) {
      throw new Error("The backend returned an invalid departments response.");
    }
    return availableDepartments;
  }, []);

  const handleBackendSuccess = useCallback(availableDepartments => {
    setDepartments(availableDepartments);
    setDepartment(current => current || availableDepartments[0] || "");
    setConnection("connected");
    setError("");
  }, []);

  const handleBackendFailure = useCallback(() => {
    setConnection("disconnected");
    setError("Could not connect to the backend. Check that the API is running, then retry.");
  }, []);

  const checkBackend = useCallback(async () => {
    try {
      handleBackendSuccess(await fetchDepartments());
    } catch {
      handleBackendFailure();
    }
  }, [fetchDepartments, handleBackendFailure, handleBackendSuccess]);

  useEffect(() => {
    fetchDepartments().then(handleBackendSuccess).catch(handleBackendFailure);
  }, [fetchDepartments, handleBackendFailure, handleBackendSuccess]);

  const parsedYear = Number(year);
  const validYear = Number.isInteger(parsedYear) && parsedYear >= 1 && parsedYear <= 9999;
  const daysInMonth = validYear ? getDaysInMonth(parsedYear, month) : 31;

  const updateYear = value => {
    setYear(value);
    const nextYear = Number(value);
    if (Number.isInteger(nextYear) && nextYear >= 1 && nextYear <= 9999) {
      setDay(current => Math.min(current, getDaysInMonth(nextYear, month)));
    }
    setValidationError("");
  };

  const updateMonth = value => {
    const nextMonth = Number(value);
    setMonth(nextMonth);
    if (validYear) {
      setDay(current => Math.min(current, getDaysInMonth(parsedYear, nextMonth)));
    }
    setValidationError("");
  };

  const predict = async () => {
    if (!department) {
      setValidationError("Choose a department before starting the forecast.");
      return;
    }
    if (!validYear) {
      setValidationError("Enter a whole year between 1 and 9999.");
      return;
    }
    if (!Number.isInteger(day) || day < 1 || day > getDaysInMonth(parsedYear, month)) {
      setValidationError("Choose a valid day for the selected month and year.");
      return;
    }

    setValidationError("");
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await axios.post(`${API}/api/predict`, {
        department,
        year: parsedYear,
        month: Number(month),
        day: Number(day)
      });

      setResult(response.data);
    } catch (err) {
      if (!err.response) {
        setConnection("disconnected");
      }
      setError(err.response?.data?.detail || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const pageCopy = {
    dashboard: ["AI Demand Forecasting", "Predict future sales and make smarter inventory decisions."],
    sales: ["Sales Analysis", "Explore the monthly sales trend for your forecast."],
    departments: ["Department Insights", "Review the best-performing departments and recommendations."]
  }[activeView];

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <h2><span aria-hidden="true">▥</span> DemandAI</h2>
          <p>FORECASTING SYSTEM</p>
        </div>
        <nav className="navigation" aria-label="Main navigation">
          {navigation.map(item => (
            <button
              className={`nav-item${activeView === item.id ? " active" : ""}`}
              key={item.id}
              onClick={() => setActiveView(item.id)}
              aria-current={activeView === item.id ? "page" : undefined}
            >
              <span className="nav-icon" aria-hidden="true">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">Plan smarter. Stock better.</div>
      </aside>

      <main className="main">
        <header className="page-header">
          <div>
            <h1>{pageCopy[0]}</h1>
            <p>{pageCopy[1]}</p>
          </div>
        </header>

        {error && (
          <div className="error" role="alert">
            <span>{error}</span>
            {connection === "disconnected" && (
              <button
                className="retry-button"
                onClick={() => {
                  setConnection("checking");
                  checkBackend();
                }}
              >
                Retry connection
              </button>
            )}
          </div>
        )}

        {activeView === "dashboard" && (
          <section className="panel" aria-labelledby="configuration-title">
            <h2 id="configuration-title">Forecast Configuration</h2>
            <p className="section-description">
              Choose a department and target date. The forecast estimates weekly sales for that selection.
            </p>
            <div className="inputs">
              <label>
                Department
                <select
                  value={department}
                  onChange={event => {
                    setDepartment(event.target.value);
                    setValidationError("");
                  }}
                  disabled={!departments.length}
                >
                  {departments.map(item => <option key={item} value={item}>{item}</option>)}
                </select>
                <span className="field-help">Select the department you want to forecast.</span>
              </label>

              <label>
                Year
                <input
                  type="number"
                  min="1"
                  max="9999"
                  step="1"
                  value={year}
                  onChange={event => updateYear(event.target.value)}
                  aria-invalid={Boolean(validationError && !validYear)}
                />
                <span className="field-help">Enter a whole year from 1 to 9999.</span>
              </label>

              <label>
                Month
                <select value={month} onChange={event => updateMonth(event.target.value)}>
                  {Array.from({ length: 12 }, (_, index) => (
                    <option key={index + 1} value={index + 1}>
                      {new Date(2027, index).toLocaleString("en", { month: "long" })}
                    </option>
                  ))}
                </select>
                <span className="field-help">Choose the month to forecast.</span>
              </label>

              <label>
                Day
                <select value={day} onChange={event => {
                  setDay(Number(event.target.value));
                  setValidationError("");
                }}>
                  {Array.from({ length: daysInMonth }, (_, index) => (
                    <option key={index + 1} value={index + 1}>{index + 1}</option>
                  ))}
                </select>
                <span className="field-help">Days adjust to the selected month.</span>
              </label>

              <button className="primary-button" onClick={predict} disabled={!department || loading || connection !== "connected"}>
                {loading ? "Predicting..." : "🚀 Analyze Demand"}
              </button>
            </div>
            {validationError && <p className="validation-error" role="alert">{validationError}</p>}
            {result && (
              <div className="cards dashboard-results">
                <div className="card">
                  <p>Predicted Weekly Sales</p>
                  <h2>₹{result.predictedSales.toLocaleString("en-IN")}</h2>
                </div>
                <div className="card">
                  <p>Demand Level</p>
                  <h2>{result.demandLevel}</h2>
                </div>
                <div className="card">
                  <p>Best Department</p>
                  <h2>{result.bestDepartment}</h2>
                </div>
              </div>
            )}
          </section>
        )}

        {activeView === "sales" && (
          <section className="panel chart-panel">
            <h2>Monthly Sales Comparison</h2>
            {result ? (
              <ResponsiveContainer width="100%" height={340}>
                <LineChart data={result.trendData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="month" />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="selectedDepartment" name="Selected Department" stroke="#2563eb" strokeWidth={3} />
                  <Line type="monotone" dataKey="bestDepartment" name="Best Department" stroke="#16a34a" strokeWidth={3} />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <p className="empty-state">Run a forecast from the Dashboard to see sales analysis here.</p>
            )}
          </section>
        )}

        {activeView === "departments" && (
          <>
            {result ? (
              <>
                <section className="cards">
                  <div className="card">
                    <p>Best Department</p>
                    <h2>{result.bestDepartment}</h2>
                  </div>
                  <div className="panel recommendation">
                    <h2>Business Recommendation</h2>
                    <p>{result.recommendation}</p>
                  </div>
                </section>
                <section className="panel chart-panel">
                  <h2>Top 10 Departments</h2>
                  <ResponsiveContainer width="100%" height={360}>
                    <BarChart data={result.topDepartments} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis type="number" />
                      <YAxis type="category" dataKey="department" width={110} />
                      <Tooltip />
                      <Bar dataKey="averageSales" fill="#2563eb" />
                    </BarChart>
                  </ResponsiveContainer>
                </section>
              </>
            ) : (
              <section className="panel">
                <p className="empty-state">Run a forecast from the Dashboard to see department insights here.</p>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}

export default App;
