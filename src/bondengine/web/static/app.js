/* Small progressive-enhancement script (<= 150 lines, no frameworks) */
(function () {
  "use strict";

  var EXAMPLES = {
    example_ncd: {
      instrument_id: "EXAMPLE-NCD-2031",
      kind: "fixed",
      currency: "INR",
      face_value: "100",
      issue_date: "2024-03-15",
      maturity_date: "2031-03-15",
      coupon_rate: "8.25",
      frequency: "2",
      day_count: "30/360 US",
      business_day_convention: "following",
      maturity_business_day_convention: "preceding",
      calendar: "sample-weekends-only",
      end_of_month: false,
      redemption_pct: "100",
      settlement_date: "2026-06-18",
      mode: "price_from_yield",
      yield_pct: "7.90",
      compounding: "semi_annual"
    },
    zero_coupon: {
      instrument_id: "ZERO-5Y-2031",
      kind: "zero",
      currency: "INR",
      face_value: "100",
      issue_date: "2026-01-01",
      maturity_date: "2031-01-01",
      coupon_rate: "0",
      frequency: "0",
      day_count: "ACT/365F",
      business_day_convention: "following",
      maturity_business_day_convention: "following",
      calendar: "sample-weekends-only",
      end_of_month: false,
      redemption_pct: "100",
      settlement_date: "2026-06-18",
      mode: "price_from_yield",
      yield_pct: "7.10",
      compounding: "annual"
    }
  };

  function toggleKindFields() {
    var kindSel = document.getElementById("field_kind");
    if (!kindSel) return;
    var kind = kindSel.value;
    var stepBox = document.getElementById("section_step_up");
    var amortBox = document.getElementById("section_amortizing");
    if (stepBox) stepBox.classList.toggle("hidden", kind !== "step_up");
    if (amortBox) amortBox.classList.toggle("hidden", kind !== "amortizing");
  }

  var kindSel = document.getElementById("field_kind");
  if (kindSel) {
    kindSel.addEventListener("change", toggleKindFields);
    toggleKindFields();
  }

  var exampleSel = document.getElementById("load_example_select");
  if (exampleSel) {
    exampleSel.addEventListener("change", function () {
      var data = EXAMPLES[exampleSel.value];
      if (!data) return;
      Object.keys(data).forEach(function (k) {
        var el = document.getElementById("field_" + k);
        if (!el) return;
        if (el.type === "checkbox") {
          el.checked = Boolean(data[k]);
        } else {
          el.value = String(data[k]);
        }
      });
      var radios = document.querySelectorAll('input[name="mode"]');
      radios.forEach(function (r) {
        r.checked = r.value === data.mode;
      });
      toggleKindFields();
    });
  }

  var copyBtn = document.getElementById("copy_csv_btn");
  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      var tbl = document.getElementById("cashflows_table");
      if (!tbl || !navigator.clipboard) return;
      var lines = [];
      tbl.querySelectorAll("tr").forEach(function (tr) {
        var cells = [];
        tr.querySelectorAll("th, td").forEach(function (td) {
          cells.push(td.textContent.trim().replace(/,/g, ""));
        });
        lines.push(cells.join(","));
      });
      navigator.clipboard.writeText(lines.join("\n"));
      copyBtn.textContent = "Copied CSV";
    });
  }

  document.querySelectorAll("th.sortable").forEach(function (th, colIdx) {
    th.addEventListener("click", function () {
      var table = th.closest("table");
      var tbody = table ? table.querySelector("tbody") : null;
      if (!tbody) return;
      var asc = th.getAttribute("data-dir") !== "asc";
      th.setAttribute("data-dir", asc ? "asc" : "desc");
      var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
      rows.sort(function (a, b) {
        var va = a.children[colIdx].textContent.trim().replace(/,/g, "");
        var vb = b.children[colIdx].textContent.trim().replace(/,/g, "");
        var na = Number(va);
        var nb = Number(vb);
        if (!Number.isNaN(na) && !Number.isNaN(nb) && va !== "" && vb !== "") {
          return asc ? na - nb : nb - na;
        }
        return asc ? va.localeCompare(vb) : vb.localeCompare(va);
      });
      rows.forEach(function (r) {
        tbody.appendChild(r);
      });
    });
  });
})();
