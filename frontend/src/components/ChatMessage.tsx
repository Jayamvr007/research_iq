"use client";

import React from "react";
import ReactMarkdown from "react-markdown";

interface ChatMessageProps {
  report: string;
  citations: any[];
}

export default function ChatMessage({ report, citations }: ChatMessageProps) {
  return (
    <div className="w-full max-w-4xl mx-auto mt-8 glass-panel rounded-2xl p-8 lg:p-12 text-slate-200 shadow-2xl">
      <div className="flex justify-between items-center mb-8 border-b border-slate-700/50 pb-4">
        <h2 className="text-2xl font-bold bg-gradient-to-r from-emerald-400 to-sky-400 bg-clip-text text-transparent">
          Research Report
        </h2>
      </div>
      
      <div className="markdown-body">
        <ReactMarkdown>{report}</ReactMarkdown>
      </div>

      {citations && citations.length > 0 && (
        <div className="mt-12 pt-8 border-t border-slate-700/50">
          <h3 className="text-xl font-semibold text-slate-300 mb-4">Sources Referenced</h3>
          <ul className="space-y-3">
            {citations.map((citation: any, idx: number) => (
              <li key={idx} className="flex flex-col bg-slate-800/30 p-4 rounded-xl border border-slate-700/50">
                <div className="flex items-center space-x-2 mb-1">
                  <span className="text-sky-400 font-mono text-sm font-bold">[Source {idx + 1}]</span>
                  <span className="text-slate-300 font-medium">{citation.source || citation.url || "Internal Document"}</span>
                </div>
                <p className="text-sm text-slate-400 line-clamp-2 italic">"{citation.excerpt}"</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
