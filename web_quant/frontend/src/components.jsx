import React from "react";
import { Layers } from "lucide-react";
import { statusNames } from "./api";

export function Badge({ status }) {
  return (
    <span className={"badge " + status}>
      <span />
      {statusNames[status] || status}
    </span>
  );
}
export function Empty({ children, icon: Icon = Layers }) {
  return (
    <div className="empty">
      <Icon size={27} />
      <p>{children}</p>
    </div>
  );
}
