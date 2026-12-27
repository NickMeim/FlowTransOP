suppressPackageStartupMessages({library(ggplot2);library(patchwork)})
args <- commandArgs(trailingOnly=TRUE)
src <- args[1]; out <- args[2]
read_source <- function(f) read.csv(file.path(src,f),check.names=FALSE)
base <- theme_classic(base_size=9, base_family="Arial") +
  theme(axis.text=element_text(size=8,colour="#24282b"),
        axis.title=element_text(size=9),plot.title=element_text(size=9.6,face="bold"),
        axis.line=element_line(linewidth=.32),axis.ticks=element_line(linewidth=.3),
        plot.margin=margin(4,4,4,3))
box_panel <- function(filename,title) {
  scores <- read_source(filename)
  fields <- setdiff(names(scores),c("translation","fold"))
  means <- aggregate(scores[fields],list(translation=scores$translation),mean)
  stopifnot(nrow(means)==16,all(table(scores$translation)==5))
  long <- stack(means[fields])
  labels <- c("Weighted 4"="Weighted, 4","Weighted 16"="Weighted, 16",
              "Weighted Full"="Weighted, all","Consensus decoder"="Consensus\ndecoder")
  axnames <- ifelse(fields %in% names(labels), labels[fields], fields)
  ggplot(long,aes(ind,values))+
    geom_boxplot(width=.50,linewidth=.39,outlier.shape=NA,fill="white")+
    geom_point(position=position_jitter(width=.16,height=0,seed=182),
               colour="#26647a",alpha=.80,size=1.28)+
    scale_x_discrete(labels=setNames(axnames,fields))+
    scale_y_continuous(breaks=seq(0,.8,.2))+
    coord_cartesian(ylim=c(0,.9))+
    labs(x=NULL,y="Pooled Pearson r",title=title)+base+
    theme(axis.text.x=element_text(angle=43,hjust=1,vjust=1))
}
s <- read_source("figure3d_revised_summary.csv")
folds <- read_source("figure3d_revised_fold_scores.csv")
# The reference describes the full cohort. Fold-specific scores are audit data only.
ref <- read_source("figure3d_direct_reference.csv")
stopifnot(nrow(ref)==1, ref$cohort=="sample_len1968", ref$n_unique_pairs==406,
          is.finite(ref$pooled_r), abs(ref$pooled_r)<=1)
ref$method <- "Direct translation"
s <- subset(s, method != ref$method)
folds <- subset(folds, method != ref$method)
check <- aggregate(r~method+budget,folds,mean)
chk <- merge(s, check, by=c("budget","method"))
stopifnot(nrow(chk)==nrow(s),all(s$folds==5),max(abs(chk$mean-chk$r))<1e-10,
          max(abs(s$sd/sqrt(s$folds)-s$se))<1e-10)
methods <- c("AutoTransOP","FlowTransOP paired","FlowTransOP unpaired","FlowTransOP hybrid","Consensus decoder","Direct translation")
pal <- setNames(c("#0072B2","#D55E00","#946195","#008367","#B77700","#44484B"),methods)
shapes <- setNames(c(16,17,15,18,8,NA),methods)
types <- setNames(c("solid","solid","solid","longdash","dotted","dashed"),methods)
stopifnot(setequal(s$method, methods[-length(methods)]))
keys <- c(methods[-length(methods)],sprintf("Direct translation (r = %.3f)",ref$pooled_r))
s$method <- factor(s$method,levels=methods)
rec <- read_source("reconstructed_folds.csv")
stopifnot(nrow(rec)==10, all(table(rec$budget,rec$fold)==1),
          all(tapply(rec$n_fits,rec$budget,sum)==c(139,127)))
points_rec <- aggregate(r~budget,rec,mean)
points_rec$se <- aggregate(r~budget,rec,sd)$r/sqrt(5)
stopifnot(all(round(points_rec$r,3)==c(.386,.378)))
s <- rbind(s[,c("budget","method","mean","se")],
           data.frame(budget=points_rec$budget, method="Consensus decoder",
                      mean=points_rec$r, se=points_rec$se))
s$method <- factor(s$method,levels=methods)
s <- s[order(s$method,s$budget),]
stopifnot(!anyDuplicated(s[c("method","budget")]),sum(s$method=="Consensus decoder")==8)
curve <- function(d,title,zoom=FALSE) {
  ggplot(d,aes(budget,mean,group=method))+
    geom_ribbon(data=subset(d,method!="Consensus decoder"),
                aes(ymin=mean-se,ymax=mean+se,fill=method),
                alpha=.12,colour=NA,show.legend=FALSE)+
    geom_ribbon(data=subset(d,method=="Consensus decoder"),
                aes(ymin=mean-se,ymax=mean+se),
                fill=unname(pal["Consensus decoder"]),alpha=.28,
                colour="#A06C27",linewidth=.24,outline.type="both",show.legend=FALSE)+
    geom_hline(data=ref,aes(yintercept=pooled_r,colour=method,linetype=method),
               linewidth=.55,show.legend=FALSE)+
    geom_line(aes(colour=method,linetype=method),linewidth=.55,show.legend=TRUE)+
    geom_point(aes(colour=method,shape=method),size=1.5,stroke=.55)+
    scale_colour_manual(values=pal,limits=methods,labels=keys,name=NULL)+scale_shape_manual(values=shapes,limits=methods,labels=keys,name=NULL)+
    scale_linetype_manual(values=types,limits=methods,labels=keys,name=NULL)+scale_fill_manual(values=pal,guide="none")+
    scale_x_continuous(breaks=if(zoom)c(1,2,3,7,16,24,32) else seq(0,250,50))+
    scale_y_continuous(breaks=seq(.2,.8,.2),minor_breaks=seq(.1,.8,.1))+
    coord_cartesian(ylim=c(.15,.80))+
    labs(title=title,x="Revealed training pairs",y="Pooled Pearson r")+
    base+theme(axis.line=element_blank(),axis.ticks=element_blank(),
       panel.grid.major=element_line(colour="#dedfe0",linewidth=.4),
       panel.grid.minor=element_line(colour="#eeeeee",linewidth=.25),
       axis.title=element_text(face="bold",size=8.5),axis.text=element_text(face="bold",colour="#56595b"),
       legend.key.width=grid::unit(13,"pt"),legend.text=element_text(size=8))
}
a <- box_panel("figure3a_banks.csv","A   Shared genes across cell lines")
b <- box_panel("figure3b_banks.csv","B   Consensus-decoder comparison")
c <- curve(s,"C   A375 and HT29")
d <- curve(subset(s,budget<50),"D   Low-pair budgets",TRUE)
whole <- wrap_plots(a,b,c,d,ncol=2,guides="collect",heights=c(1,1)) &
  theme(legend.position="bottom",legend.box.margin=margin(-2,0,0,0),
        legend.key.height=grid::unit(10,"pt"), legend.text=element_text(size=8))
# Use one combined key for colour, shape and line type.
whole <- whole & guides(colour=guide_legend(nrow=2,byrow=TRUE),
  shape=guide_legend(nrow=2,byrow=TRUE),linetype=guide_legend(nrow=2,byrow=TRUE))
for (ext in c("pdf","png")) {
  device <- if(ext=="pdf") grDevices::cairo_pdf else "png"
  ggsave(file.path(out,paste0("Figure_3.",ext)),whole,width=6.5,height=5.75,
         units="in",dpi=420,device=device,bg="white")
}


panels <- wrap_plots(c,d,ncol=2,guides="collect") &
  theme(legend.position="bottom",legend.box.margin=margin(-2,0,0,0),
        legend.key.height=grid::unit(10,"pt"),legend.text=element_text(size=8)) &
  guides(colour=guide_legend(nrow=2,byrow=TRUE),shape=guide_legend(nrow=2,byrow=TRUE),
         linetype=guide_legend(nrow=2,byrow=TRUE))
ggsave(file.path(out,"Figure_3CD.png"),panels,width=6.5,height=3.0,units="in",dpi=420,bg="white")
