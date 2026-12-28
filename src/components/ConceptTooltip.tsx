import React, { useState, useRef, useEffect } from 'react';
import { GLOSSARY_DICTIONARY } from '../data/glossaryData';
import { GlossaryEntry } from '../types';
import {
  Lightbulb,
  FileCode,
  Target,
  HelpCircle,
  X,
  Info
} from 'lucide-react';

interface ConceptTooltipProps {
  term: string;
  children?: React.ReactNode;
  showIndicator?: boolean;
  className?: string;
  side?: 'top' | 'bottom' | 'auto';
  onExploreTerm?: (termId: string) => void;
}

export const ConceptTooltip: React.FC<ConceptTooltipProps> = ({
  term,
  children,
  showIndicator = true,
  className = '',
  side = 'auto'
}) => {
  const [isOpen, setIsOpen] = useState<boolean>(false);
  const [activeTermId, setActiveTermId] = useState<string>(term);
  const [popoverPos, setPopoverPos] = useState<{ top: number; left: number; placeAbove: boolean }>({
    top: 0,
    left: 0,
    placeAbove: true
  });

  const triggerRef = useRef<HTMLSpanElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const closeTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    setActiveTermId(term);
  }, [term]);

  const entry: GlossaryEntry | undefined = GLOSSARY_DICTIONARY[activeTermId] || GLOSSARY_DICTIONARY[term];

  const updatePosition = () => {
    if (!triggerRef.current) return;
    const rect = triggerRef.current.getBoundingClientRect();
    const popoverWidth = 370;
    const popoverHeight = 350;

    let placeAbove = true;
    if (side === 'bottom') placeAbove = false;
    else if (side === 'top') placeAbove = true;
    else placeAbove = rect.top >= popoverHeight + 20;

    let left = rect.left + rect.width / 2 - popoverWidth / 2;
    if (left < 15) left = 15;
    if (left + popoverWidth > window.innerWidth - 15) {
      left = window.innerWidth - popoverWidth - 15;
    }

    const top = placeAbove ? rect.top - 10 : rect.bottom + 10;
    setPopoverPos({ top, left, placeAbove });
  };

  const handleMouseEnter = () => {
    if (closeTimeoutRef.current) clearTimeout(closeTimeoutRef.current);
    updatePosition();
    setIsOpen(true);
  };

  const handleMouseLeave = () => {
    closeTimeoutRef.current = setTimeout(() => {
      setIsOpen(false);
      setActiveTermId(term);
    }, 220);
  };

  const handleClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!isOpen) {
      updatePosition();
      setIsOpen(true);
    } else {
      setIsOpen(false);
    }
  };

  if (!entry) {
    return <span className={className}>{children}</span>;
  }

  return (
    <span
      ref={triggerRef}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onClick={handleClick}
      className={`inline-flex items-center cursor-help group transition-colors relative ${className} ${
        showIndicator ? 'border-b border-dashed border-indigo-400/60 hover:border-indigo-400 hover:text-indigo-300' : ''
      }`}
    >
      <span>{children || entry.termFa}</span>
      {showIndicator && (
        <span className="opacity-0 group-hover:opacity-100 transition-opacity ml-1 rtl:mr-1 rtl:ml-0 inline-block text-indigo-400">
          <HelpCircle className="w-3 h-3 inline" />
        </span>
      )}

      {isOpen && (
        <div
          ref={popoverRef}
          onMouseEnter={handleMouseEnter}
          onMouseLeave={handleMouseLeave}
          style={{
            position: 'fixed',
            top: popoverPos.placeAbove ? undefined : `${popoverPos.top}px`,
            bottom: popoverPos.placeAbove ? `${window.innerHeight - popoverPos.top}px` : undefined,
            left: `${popoverPos.left}px`,
            width: '370px',
            maxWidth: 'calc(100vw - 30px)',
            zIndex: 99999
          }}
          className="rounded-xl border border-white/[0.15] bg-[#11161F] shadow-2xl p-4 text-[#E6EDF3] text-xs pointer-events-auto select-text"
          dir="rtl"
        >
          <div className="flex items-start justify-between border-b border-white/[0.08] pb-2.5 gap-2">
            <div>
              <div className="text-[10px] font-mono text-indigo-300">
                {entry.categoryLabelFa} {entry.pronunciation ? `• ${entry.pronunciation}` : ''}
              </div>
              <h4 className="text-sm font-bold text-white mt-0.5">{entry.termFa}</h4>
              <p className="text-[11px] font-mono text-[#8B949E]" dir="ltr">
                {entry.termEn}
              </p>
            </div>
            <button
              onClick={(e) => {
                e.stopPropagation();
                setIsOpen(false);
              }}
              className="text-[#8B949E] hover:text-white p-1 rounded hover:bg-white/[0.06] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="space-y-2.5 mt-3 max-h-[340px] overflow-y-auto pr-1">
            <div className="console-subpanel p-2.5 space-y-1">
              <span className="font-semibold text-amber-300 flex items-center gap-1.5 text-[11px]">
                <Info className="w-3.5 h-3.5" />
                <span>توضیح ساده:</span>
              </span>
              <p className="text-[#E6EDF3] leading-relaxed text-[11px]">{entry.simpleExplanationFa}</p>
            </div>

            <div className="console-subpanel p-2.5 space-y-1">
              <span className="font-semibold text-emerald-300 flex items-center gap-1.5 text-[11px]">
                <Lightbulb className="w-3.5 h-3.5" />
                <span>مثال:</span>
              </span>
              <p className="text-[#8B949E] leading-relaxed text-[11px]">{entry.concreteExampleFa}</p>
            </div>

            <div className="console-subpanel p-2.5 space-y-1.5">
              <span className="font-semibold text-indigo-300 flex items-center gap-1.5 text-[11px]">
                <FileCode className="w-3.5 h-3.5" />
                <span>فرمول و جزئیات فنی:</span>
              </span>
              <p className="text-[#8B949E] leading-relaxed text-[11px]">{entry.technicalDetailsFa}</p>
              {entry.formulaOrSyntax && (
                <div className="font-mono text-[10px] bg-[#090C10] p-2 rounded border border-white/[0.06] text-cyan-300 text-center overflow-x-auto" dir="ltr">
                  {entry.formulaOrSyntax}
                </div>
              )}
            </div>

            <div className="console-subpanel p-2.5 space-y-1">
              <span className="font-semibold text-violet-300 flex items-center gap-1.5 text-[11px]">
                <Target className="w-3.5 h-3.5" />
                <span>نقش در پژوهش Future-KL:</span>
              </span>
              <p className="text-[#8B949E] leading-relaxed text-[11px]">{entry.futureKlRoleFa}</p>
            </div>

            {entry.relatedTerms && entry.relatedTerms.length > 0 && (
              <div className="pt-2 border-t border-white/[0.07]">
                <span className="text-[10px] text-[#8B949E] block mb-1.5">مفاهیم مرتبط:</span>
                <div className="flex flex-wrap gap-1.5">
                  {entry.relatedTerms.map((relId) => {
                    const relEntry = GLOSSARY_DICTIONARY[relId];
                    if (!relEntry) return null;
                    return (
                      <button
                        key={relId}
                        onClick={(e) => {
                          e.stopPropagation();
                          setActiveTermId(relId);
                        }}
                        className="px-2 py-0.5 rounded text-[10px] bg-[#0B0F15] hover:bg-indigo-600 text-[#E6EDF3] hover:text-white border border-white/[0.08] cursor-pointer transition"
                      >
                        {relEntry.termFa.split('(')[0].trim()}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </span>
  );
};
