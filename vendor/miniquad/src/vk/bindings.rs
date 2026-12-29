use super::*;

// Bind groups keep image resources alive, so bound the cache even if a chart
// uses a different combination on every draw. A miss is uncommon after warmup.
const MAX_IMAGE_GROUPS: usize = 128;

struct Images {
    versions: Box<[(wgpu::TextureView, wgpu::Sampler)]>,
    group: wgpu::BindGroup,
    last_used: u64,
}

#[derive(Default)]
pub(super) struct ImageCache {
    groups: HashMap<Box<[u32]>, Images>,
    ids: Vec<u32>,
    tick: u64,
    bound: Option<wgpu::BindGroup>,
}

impl ImageCache {
    pub fn begin_pass(&mut self) {
        self.bound = None;
    }

    pub fn invalidate(&mut self, id: u32) {
        self.groups.retain(|ids, _| !ids.contains(&id));
        self.bound = None;
    }

    pub fn bind(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        textures: &HashMap<u32, GpuTexture>,
        epoch: u64,
        images: &[Texture],
        slots: &[usize],
    ) {
        // Group 1 has one identical view/sampler pair per used slot. The
        // ordered list of IDs encodes the layout as well as the bindings.
        self.ids.clear();
        self.ids
            .extend(slots.iter().map(|&slot| images.get(slot).map_or(0, |image| image.texture)));
        self.tick += 1;
        let image = |id: &u32| {
            let t = textures.get(id).unwrap_or_else(|| &textures[&0]);
            t.sampled.set(epoch);
            t
        };
        if let Some(cached) = self.groups.get_mut(self.ids.as_slice()) {
            // Resizing, mip generation or a changed filter can leave the
            // logical ID intact. Verify the underlying resources as well.
            if cached.versions.iter().zip(&self.ids).all(|((view, sampler), id)| {
                let t = image(id);
                t.view == *view && t.sampler == *sampler
            }) {
                cached.last_used = self.tick;
                if self.bound.as_ref() != Some(&cached.group) {
                    pass.set_bind_group(1, &cached.group, &[]);
                    self.bound = Some(cached.group.clone());
                }
                return;
            }
        }

        let mut entries = Vec::with_capacity(2 * self.ids.len());
        let mut versions = Vec::with_capacity(self.ids.len());
        for (i, id) in self.ids.iter().enumerate() {
            let t = image(id);
            versions.push((t.view.clone(), t.sampler.clone()));
            entries.push(wgpu::BindGroupEntry {
                binding: 2 * i as u32,
                resource: wgpu::BindingResource::TextureView(&t.view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2 * i as u32 + 1,
                resource: wgpu::BindingResource::Sampler(&t.sampler),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Phira images"),
            layout,
            entries: &entries,
        });
        pass.set_bind_group(1, &group, &[]);
        self.bound = Some(group.clone());
        if self.groups.len() >= MAX_IMAGE_GROUPS {
            let oldest = self.groups.values().map(|entry| entry.last_used).min().unwrap();
            self.groups.retain(|_, entry| entry.last_used != oldest);
        }
        self.groups.insert(
            self.ids.clone().into_boxed_slice(),
            Images {
                versions: versions.into_boxed_slice(),
                group,
                last_used: self.tick,
            },
        );
    }
}
