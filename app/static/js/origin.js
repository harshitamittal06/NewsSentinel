// Read only a wire-service dateline at the start of the supplied text.
function getDatelineLocation(text) {
  const dateline = text.trim().match(
    /^([\p{L}][\p{L}\p{M} .,'’()-]{1,79}?)\s+\((?:Reuters|AP|AFP)\)\s*[-–—]/iu
  );
  return dateline?.[1].trim() || "";
}

function showReportingLocation(enteredLocation, article, headline) {
  const datelineLocation = getDatelineLocation(article) || getDatelineLocation(headline);
  const location = enteredLocation || datelineLocation;
  const card = document.getElementById("origin-result-template").content.cloneNode(true);
  card.querySelector(".origin-location").textContent = location || "Location unknown";
  card.querySelector(".origin-source").textContent = enteredLocation
    ? "Your suggestion · Unverified"
    : datelineLocation
      ? "From the article’s dateline · Unverified"
      : "No recognized dateline or location provided.";
  document.querySelector("#analysis-result-container .result-card-header")
    .after(card);
}
